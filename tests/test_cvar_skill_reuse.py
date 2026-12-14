"""Reusing a stored CVaR skill: approval -> certificate -> save -> reload -> recheck -> selection.

A skill CVaR admitted after PDS failed is stored as a CVAR certificate. It is
reused later only while it still qualifies: its CVaR, under the selector's
current priority distribution and current risk level, must still be >= 0.
Changed priorities, or a stricter risk level, make the selector pass it over.

The MDN here is scripted, so each distribution is exact.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from certification.certificate_schema import Certificate
from certification.cvar_test import CVaRGate
from generator.mdn import MotiveDecompositionNetwork
from generator.mdn_runtime_selector import MDNRuntimeSelector
from library.skill_library import SkillLibrary
from library.skill_selector import SkillSelector
from utils.mdn_contracts import CandidateSkillRecord
from utils.mdn_runtime_pipeline import (
    RuntimeCertificationPipeline,
    RuntimePipelineConfig,
    certification_result_to_certificate_kwargs,
)
from utils.weight_set_store import WeightSetStore

KEY = np.array([0.1, 0.2], dtype=np.float32)
OBS = np.array([0.3, 0.4], dtype=np.float32)
ON_THE_WINNING_OBJECTIVE = (1000.0, 1.0)  # weight almost all on the objective the skill gains on
ON_THE_LOSING_OBJECTIVE = (1.0, 1000.0)
TAIL_LEVEL = 0.1


class ScriptedModel:
    """An MDN stand-in: a fixed concentration and an all-permitting region."""

    device = "cpu"
    input_dim = 2
    num_objectives = 2

    def __init__(self, alpha) -> None:
        self.alpha = tuple(alpha)

    def forward_inference(self, context):
        return torch.tensor(self.alpha, dtype=torch.float32), torch.tensor((1.0, 1.0), dtype=torch.float32)

    def to(self, device):
        return self

    def eval(self):
        return self


def _approve(delta_r=0.0, delta_n=(1.0, -1.0), alpha=ON_THE_WINNING_OBJECTIVE, **options):
    """Certify one skill that fails PDS (worst case delta_r - 1) and passes CVaR."""
    pipeline = RuntimeCertificationPipeline(
        model=ScriptedModel(alpha),
        weight_store=WeightSetStore(num_objectives=2),
        config=RuntimePipelineConfig(gate_type="PDS", use_cvar=True, train_support_after_certify=False,
                                     cvar_confidence=TAIL_LEVEL, **options),
    )
    torch.manual_seed(0)
    (record,) = pipeline.certify_candidate_skills(
        context=KEY, baseline_stats={},
        candidate_skills=[CandidateSkillRecord(skill_id="tradeoff", delta_r=delta_r, delta_n=delta_n,
                                               is_certified=False, gate_type="PDS", epsilon=0.0)],
    )
    assert record.is_certified
    return pipeline.get_certification_result(context=KEY, skill_id="tradeoff")


def _certificate(result) -> Certificate:
    return Certificate(**certification_result_to_certificate_kwargs(
        result, timestamp="2026-12-14T00:00:00+00:00", seed=0, gamma=1.0, baseline_id="noop",
        environment="test", episode_length=1, version="1",
    ))


def _pds_certificate() -> Certificate:
    return Certificate(
        skill_id="steady", gate_type="PDS", delta_r=0.2, delta_n=(0.1, 0.1), admission_margin=0.3, epsilon=0.0,
        timestamp="2026-12-14T00:00:00+00:00", seed=0, gamma=1.0, baseline_id="noop", environment="test",
        episode_length=1, version="1",
    )


def _add(library: SkillLibrary, certificate: Certificate) -> None:
    assert library.add_skill(
        certificate.skill_id, certificate, policy=lambda obs: 0,
        weight_region_type=certificate.weight_region_type,
        certification_context=certificate.certification_context, mdn_alpha=certificate.mdn_alpha,
        wx_support_directions=certificate.wx_support_directions, wx_support_values=certificate.wx_support_values,
    )


def _saved_library(tmp_path, *certificates) -> str:
    library = SkillLibrary(save_path=str(tmp_path / "library.json"))
    for certificate in certificates:
        _add(library, certificate)
    library.save()
    return str(tmp_path / "library.json")


def _reloaded(path: str) -> SkillLibrary:
    library = SkillLibrary(save_path=path)
    library.load()
    for skill_id in [entry.skill_id for entry in library.get_admitted_skills()]:
        library.register_policy(skill_id, lambda obs: 0)
    return library


def _runtime_selector(alpha) -> MDNRuntimeSelector:
    model = MotiveDecompositionNetwork(input_dim=2, num_objectives=2)
    model.forward_inference = ScriptedModel(alpha).forward_inference
    return MDNRuntimeSelector(model, device="cpu")


def _skill_selector(library, alpha) -> SkillSelector:
    model = MotiveDecompositionNetwork(input_dim=2, num_objectives=2)
    model.forward_inference = ScriptedModel(alpha).forward_inference
    return SkillSelector(library, mdn=model)


# --- point 2: every CVaR approval keeps the evidence to reproduce it -------------------


def test_every_cvar_approval_can_become_a_certificate():
    """CVaR on, and neither a configured seed nor verdict recording: the approval still carries everything."""
    result = _approve()
    assert result.admission_route == "CVAR"
    assert result.cvar_seed is not None and result.cvar_samples == 1000
    assert result.admission_margin == result.cvar_value >= 0.0 and result.base_margin == pytest.approx(-1.0)
    certificate = _certificate(result)
    again = CVaRGate(confidence=certificate.cvar_confidence, n_samples=certificate.cvar_samples).get_cvar(
        certificate.delta_r, np.asarray(certificate.delta_n), np.asarray(certificate.mdn_alpha),
        seed=certificate.cvar_seed,
    )
    assert again == certificate.cvar_value, "the evidence reproduces the approval exactly"


def test_candidate_records_accept_cvar():
    record = CandidateSkillRecord(skill_id="s", delta_r=0.0, delta_n=(1.0, -1.0), is_certified=True, gate_type="cvar")
    assert record.gate_type == "CVAR"
    with pytest.raises(ValueError, match="gate_type"):
        CandidateSkillRecord(skill_id="s", delta_r=0.0, delta_n=(1.0, -1.0), is_certified=True, gate_type="XYZ")


# --- point 3: the complete reuse path --------------------------------------------------


def test_a_cvar_skill_is_reused_after_reload(tmp_path):
    certificate = _certificate(_approve())
    library = _reloaded(_saved_library(tmp_path, certificate))  # load() rechecks the CVaR skill
    assert library.get_skill("tradeoff").certificate == certificate

    result = _runtime_selector(ON_THE_WINNING_OBJECTIVE).select_from_library(
        OBS, library, cvar_tail_level=TAIL_LEVEL)
    assert result.selected_skill_id == "tradeoff"
    (candidate,) = result.candidate_skills
    assert candidate.gate_type == "CVAR"

    pytest.importorskip("hyperon")
    from certification.metta_storage import CertificateStore

    store = CertificateStore()
    store.add(certificate)
    store.save_to_file(tmp_path / "certificates.metta")
    reloaded = CertificateStore()
    reloaded.load_from_file(tmp_path / "certificates.metta")
    assert reloaded.query_by_gate_type("CVAR") == [certificate]


def test_a_tampered_library_file_is_refused_on_reload(tmp_path):
    path = _saved_library(tmp_path, _certificate(_approve()))
    for field, change in (("cvar_value", lambda v: v + 0.25), ("cvar_seed", lambda v: v + 1)):
        data = json.loads(open(path, encoding="utf-8").read())
        certificate = data["skills"]["tradeoff"]["certificate"]
        certificate[field] = change(certificate[field])
        if field == "cvar_value":
            certificate["admission_margin"] = certificate["cvar_value"]
        tampered = tmp_path / f"tampered_{field}.json"
        tampered.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="'tradeoff'.*fails its recheck"):
            _reloaded(str(tampered))


def test_changed_priorities_reject_a_stored_cvar_skill(tmp_path):
    library = _reloaded(_saved_library(tmp_path, _certificate(_approve()), _pds_certificate()))
    # Weight on the objective the CVaR skill loses on: its CVaR is now negative.
    result = _runtime_selector(ON_THE_LOSING_OBJECTIVE).select_from_library(
        OBS, library, cvar_tail_level=TAIL_LEVEL)
    assert result.selected_skill_id == "steady"
    assert [c.skill_id for c in result.candidate_skills] == ["steady"], "the CVaR skill is not admissible"

    only_cvar = _reloaded(_saved_library(tmp_path / "only", _certificate(_approve())))
    with pytest.raises(ValueError, match="at least one admissible"):
        _runtime_selector(ON_THE_LOSING_OBJECTIVE).select_from_library(OBS, only_cvar, cvar_tail_level=TAIL_LEVEL)


def test_a_stricter_risk_level_rejects_a_stored_cvar_skill(tmp_path):
    """Same distribution, a deeper tail: the skill passes at its own level and fails at the stricter one."""
    alpha, delta_n, strict = (8.0, 2.0), (1.0, -1.0), 0.01
    probe = RuntimeCertificationPipeline(
        model=ScriptedModel(alpha), weight_store=WeightSetStore(num_objectives=2),
        config=RuntimePipelineConfig(gate_type="PDS", use_cvar=True, cvar_seed=7, train_support_after_certify=False),
    )
    seed = probe._cvar_seed_for(probe.weight_store._context_key(KEY), "tradeoff")
    at_level = CVaRGate(confidence=TAIL_LEVEL, n_samples=1000).get_cvar(0.0, np.array(delta_n), np.array(alpha), seed=seed)
    at_strict = CVaRGate(confidence=strict, n_samples=1000).get_cvar(0.0, np.array(delta_n), np.array(alpha), seed=seed)
    assert at_strict < at_level
    delta_r = -(at_level + at_strict) / 2.0  # between the two: passes at TAIL_LEVEL, fails at the stricter level

    certificate = _certificate(_approve(delta_r=delta_r, delta_n=delta_n, alpha=alpha, cvar_seed=7))
    library = _reloaded(_saved_library(tmp_path, certificate, _pds_certificate()))
    selector = _runtime_selector(alpha)
    kept = selector.select_from_library(OBS, library, cvar_tail_level=TAIL_LEVEL)
    assert "tradeoff" in [c.skill_id for c in kept.candidate_skills]
    stricter = selector.select_from_library(OBS, library, cvar_tail_level=strict)
    assert [c.skill_id for c in stricter.candidate_skills] == ["steady"]


def test_a_cvar_skill_needs_the_current_risk_level(tmp_path):
    library = _reloaded(_saved_library(tmp_path, _certificate(_approve()), _pds_certificate()))
    with pytest.raises(ValueError, match="current risk level"):
        _runtime_selector(ON_THE_WINNING_OBJECTIVE).select_from_library(OBS, library)
    with pytest.raises(ValueError, match="current risk level"):
        _skill_selector(library, ON_THE_WINNING_OBJECTIVE).select_by_mdn(OBS)

    without_cvar = _reloaded(_saved_library(tmp_path / "plain", _pds_certificate()))
    assert _runtime_selector(ON_THE_WINNING_OBJECTIVE).select_from_library(OBS, without_cvar).selected_skill_id == "steady"
    assert _skill_selector(without_cvar, ON_THE_WINNING_OBJECTIVE).select_by_mdn(OBS) == "steady"


def test_skill_selector_reuses_cvar_skills_too(tmp_path):
    library = _reloaded(_saved_library(tmp_path, _certificate(_approve()), _pds_certificate()))
    for alpha in (ON_THE_WINNING_OBJECTIVE, ON_THE_LOSING_OBJECTIVE):
        runtime = _runtime_selector(alpha).select_from_library(OBS, library, cvar_tail_level=TAIL_LEVEL)
        assert _skill_selector(library, alpha).select_by_mdn(OBS, cvar_tail_level=TAIL_LEVEL) == runtime.selected_skill_id
