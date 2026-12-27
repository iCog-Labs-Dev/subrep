from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pytest

from certification.certificate_schema import Certificate
from integration.omegaclaw.adapter import OmegaRecommendationAdapter
from integration.omegaclaw.audit import JsonlAuditStore
from integration.omegaclaw.contracts import RiskBudget, SkillExclusion
from integration.omegaclaw.scenarios import predefined_scenarios
from integration.omegaclaw.service import SubRepOmegaRecommendationService
from integration.omegaclaw.synthetic_backend import SyntheticOmegaBackend
from library.skill_library import SkillLibrary


def test_risk_budget_filters_skill_before_backend_request(tmp_path):
    certificate = Certificate(
        skill_id="bounded_tradeoff",
        gate_type="PDS",
        delta_r=0.2,
        delta_n=(-0.5, -0.5),
        admission_margin=0.2,
        epsilon=0.5,
        timestamp=datetime.now(timezone.utc).isoformat(),
        seed=1,
        gamma=1.0,
        baseline_id="synthetic",
        environment="synthetic",
        episode_length=1,
        version="1.0",
    )
    library = SkillLibrary()
    assert library.add_skill("bounded_tradeoff", certificate, lambda _obs: None)
    audit_path = tmp_path / "risk.jsonl"
    service = SubRepOmegaRecommendationService(
        OmegaRecommendationAdapter(
            SyntheticOmegaBackend(),
            JsonlAuditStore(audit_path),
        )
    )

    outcome = service.recommend_from_library(
        task_context={"evidence": "SYNTHETIC"},
        objective_weights={"safety": 0.5, "efficiency": 0.5},
        objective_order=("safety", "efficiency"),
        risk_budget=RiskBudget(max_certificate_epsilon=0.1),
        skill_library=library,
        evidence_label="SYNTHETIC",
    )

    assert outcome.status == "abstained"
    record = json.loads(audit_path.read_text(encoding="utf-8"))
    assert record["request"]["admitted_skills"] == {}
    assert record["request"]["subrep_decision"]["abstain"] is True
    assert record["request"]["subrep_decision"]["reason_code"] == "NO_ADMISSIBLE_SKILLS"
    assert record["request"]["exclusions"][0]["reason_code"] == "RISK_BUDGET_EXCEEDED"


def test_reordered_named_weights_preserve_scores_and_selection(tmp_path):
    scenario = predefined_scenarios()[0]
    service = SubRepOmegaRecommendationService(
        OmegaRecommendationAdapter(
            SyntheticOmegaBackend(),
            JsonlAuditStore(tmp_path / "order.jsonl"),
        )
    )
    common = {
        "task_context": scenario.task_context,
        "objective_order": scenario.objective_order,
        "risk_budget": scenario.risk_budget,
        "skill_library": scenario.skill_library,
        "evidence_label": "SYNTHETIC",
    }

    original = service.build_request_from_library(
        objective_weights={"safety": 0.8, "efficiency": 0.2},
        **common,
    )
    reordered = service.build_request_from_library(
        objective_weights={"efficiency": 0.2, "safety": 0.8},
        **common,
    )

    original_scores = {skill.skill_id: skill.score for skill in original.admitted_skills}
    reordered_scores = {skill.skill_id: skill.score for skill in reordered.admitted_skills}
    assert original_scores == reordered_scores
    assert original.subrep_decision == reordered.subrep_decision
    assert reordered.to_dict()["objective_order"] == ["safety", "efficiency"]


def test_objective_order_must_match_named_weights(tmp_path):
    scenario = predefined_scenarios()[0]
    service = SubRepOmegaRecommendationService(
        OmegaRecommendationAdapter(
            SyntheticOmegaBackend(),
            JsonlAuditStore(tmp_path / "order.jsonl"),
        )
    )

    with pytest.raises(ValueError, match="exactly"):
        service.build_request_from_library(
            task_context=scenario.task_context,
            objective_weights=scenario.objective_weights,
            objective_order=("safety", "fuel"),
            risk_budget=scenario.risk_budget,
            skill_library=scenario.skill_library,
            evidence_label="SYNTHETIC",
        )


def _certificate(skill_id, delta_r, delta_n, **changes) -> Certificate:
    values = {
        "skill_id": skill_id,
        "gate_type": "CDS",
        "delta_r": delta_r,
        "delta_n": delta_n,
        "admission_margin": 0.1,
        "epsilon": 0.0,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": 1,
        "gamma": 1.0,
        "baseline_id": "synthetic",
        "environment": "synthetic",
        "episode_length": 1,
        "version": "1.0",
    }
    values.update(changes)
    return Certificate(**values)


def _add_wx_skill(library, skill_id, delta_r, delta_n, support_values) -> None:
    size = len(delta_n)
    region = {
        "weight_region_type": "MDN_WX",
        "certification_context": (0.0,) * size,
        "mdn_alpha": (1.0,) * size,
        "wx_support_directions": tuple(
            tuple(1.0 if row == column else 0.0 for column in range(size))
            for row in range(size)
        ),
        "wx_support_values": support_values,
    }
    certificate = _certificate(skill_id, delta_r, delta_n, **region)
    assert library.add_skill(skill_id, certificate, lambda _obs: None, **region)


def _build(service, library, *, exclusions=(), support_values=(1.0, 1.0)):
    return service.build_request_from_library(
        task_context={"evidence": "SYNTHETIC"},
        objective_weights={"safety": 0.5, "efficiency": 0.5},
        objective_order=("safety", "efficiency"),
        risk_budget=RiskBudget(max_certificate_epsilon=0.0),
        skill_library=library,
        exclusions=exclusions,
        support_directions=np.eye(2),
        support_values=np.asarray(support_values),
        evidence_label="SYNTHETIC",
    )


def _service(tmp_path) -> SubRepOmegaRecommendationService:
    return SubRepOmegaRecommendationService(
        OmegaRecommendationAdapter(
            SyntheticOmegaBackend(),
            JsonlAuditStore(tmp_path / "stages.jsonl"),
        )
    )


def test_uncovered_weight_region_is_reported_as_runtime_inadmissible(tmp_path):
    library = SkillLibrary()
    # Certified while efficiency weight <= 0.3; the current region allows up to 1.0.
    _add_wx_skill(library, "narrow_region", 0.1, (0.6, -0.4), (1.0, 0.3))

    request = _build(_service(tmp_path), library, support_values=(0.4, 1.0))

    (exclusion,) = request.exclusions
    assert exclusion.reason_code == "NOT_RUNTIME_ADMISSIBLE"
    assert exclusion.stage == "RUNTIME_ADMISSIBILITY"
    assert "not a certification failure" in exclusion.stage_description


def test_a_regional_skill_carries_its_certified_region(tmp_path):
    library = SkillLibrary()
    _add_wx_skill(library, "regional", 0.1, (0.6, -0.4), (0.8, 0.7))

    request = _build(_service(tmp_path), library, support_values=(0.8, 0.7))

    (skill,) = request.admitted_skills
    certificate = library.get_skill("regional").certificate
    assert skill.weight_region.wx_support_values == certificate.wx_support_values
    assert skill.weight_region.wx_support_directions == certificate.wx_support_directions
    assert skill.weight_region.mdn_alpha == certificate.mdn_alpha
    assert skill.weight_region.certification_context == certificate.certification_context
    evidence = request.to_dict()["audit_only_certificate_evidence"]["skills"]["regional"]
    assert evidence["wx_support_values"] == [0.8, 0.7]


def test_wrong_objective_count_is_not_reported_as_runtime_inadmissible(tmp_path):
    library = SkillLibrary()
    _add_wx_skill(library, "three_objectives", 0.5, (0.2, 0.2, 0.2), (1.0, 1.0, 1.0))

    request = _build(_service(tmp_path), library)

    (exclusion,) = request.exclusions
    assert exclusion.reason_code == "OBJECTIVE_DIMENSION_MISMATCH"
    assert exclusion.stage == "OBJECTIVE_COMPATIBILITY"


def test_caller_cannot_report_certification_failure_for_a_certified_skill(tmp_path):
    library = SkillLibrary()
    assert library.add_skill("certified", _certificate("certified", 0.2, (0.1, 0.1)), lambda _obs: None)
    exclusion = SkillExclusion(
        skill_id="certified",
        reason_code="GATE_FAILED",
        reason="Claimed gate failure.",
        evidence_label="SYNTHETIC",
    )

    with pytest.raises(ValueError, match="holds a certificate"):
        _build(_service(tmp_path), library, exclusions=(exclusion,))


@pytest.mark.parametrize(
    "reason_code",
    [
        "NOT_RUNTIME_ADMISSIBLE",
        "RISK_BUDGET_EXCEEDED",
        "INSUFFICIENT_ADMISSION_MARGIN",
        "OBJECTIVE_DIMENSION_MISMATCH",
    ],
)
def test_caller_cannot_supply_a_stage_that_subrep_computes(tmp_path, reason_code):
    exclusion = SkillExclusion(
        skill_id="anything",
        reason_code=reason_code,
        reason="Caller supplied.",
        evidence_label="SYNTHETIC",
    )

    with pytest.raises(ValueError, match="SubRep computes itself"):
        _build(_service(tmp_path), SkillLibrary(), exclusions=(exclusion,))


@pytest.mark.parametrize("reason", [
    "Failed the CDS and PDS gates.",
    "Failed the configured PDS gate; the diagnostic CVaR check passed.",
])
def test_caller_may_report_certification_failure_for_an_unadmitted_candidate(tmp_path, reason):
    exclusion = SkillExclusion(
        skill_id="rejected_candidate",
        reason_code="GATE_FAILED",
        reason=reason,
        evidence_label="SYNTHETIC",
    )

    request = _build(_service(tmp_path), SkillLibrary(), exclusions=(exclusion,))

    payload = request.to_dict()["exclusions"][0]
    assert payload["stage"] == "CERTIFICATION"
    assert payload["reason"] == reason
    assert payload["stage_description"] == (
        "Failed the configured SubRep admission checks, so it holds no certificate."
    )


def _add_cvar_skill(
    library, *, alpha=(8.0, 2.0), confidence=0.1, samples=200, seed=11, region_arguments=True
):
    """A skill the PDS gate rejects over the full simplex and CVaR admits under `alpha`.

    With `region_arguments=False` it is added as `add_skill` is called by default, so the
    library entry keeps its own default region type while the certificate holds MDN_WX.
    """
    from certification.cvar_test import CVaRGate

    delta_r, delta_n = 0.1, (0.6, -0.4)
    value = CVaRGate(confidence=confidence, n_samples=samples).get_cvar(
        delta_r, np.asarray(delta_n), np.asarray(alpha), seed=seed
    )
    assert value >= 0.0 > delta_r + min(delta_n)
    region = {
        "weight_region_type": "MDN_WX",
        "certification_context": (0.0, 0.0),
        "mdn_alpha": alpha,
        "wx_support_directions": ((1.0, 0.0), (0.0, 1.0)),
        "wx_support_values": (1.0, 1.0),
    }
    certificate = _certificate(
        "cvar_only", delta_r, delta_n, gate_type="CVAR", admission_margin=value,
        cvar_value=value, cvar_confidence=confidence, cvar_samples=samples, cvar_seed=seed,
        base_margin=delta_r + min(delta_n), **region,
    )
    entry_region = region if region_arguments else {}
    assert library.add_skill("cvar_only", certificate, lambda _obs: None, **entry_region)
    return certificate


def _cvar_arguments(library):
    return dict(
        task_context={"evidence": "SYNTHETIC"},
        objective_weights={"safety": 0.8, "efficiency": 0.2},
        objective_order=("safety", "efficiency"),
        risk_budget=RiskBudget(),
        skill_library=library,
        evidence_label="SYNTHETIC",
    )


def test_a_library_cvar_skill_is_sent_with_its_cvar_evidence(tmp_path):
    library = SkillLibrary()
    certificate = _add_cvar_skill(library)

    request = _service(tmp_path).build_request_from_library(
        **_cvar_arguments(library), mdn_alpha=np.asarray(certificate.mdn_alpha), cvar_confidence=0.1
    )

    (skill,) = request.admitted_skills
    assert skill.gate_type == "CVAR"
    assert skill.admission_margin == certificate.cvar_value
    evidence = skill.cvar_evidence
    assert (evidence.cvar_value, evidence.cvar_confidence, evidence.cvar_samples, evidence.cvar_seed) == (
        certificate.cvar_value, certificate.cvar_confidence, certificate.cvar_samples, certificate.cvar_seed
    )
    assert evidence.base_margin == certificate.base_margin < 0.0
    assert skill.weight_region.mdn_alpha == certificate.mdn_alpha


def test_a_cvar_skill_added_with_default_arguments_is_rechecked_and_explained(tmp_path):
    """A CVaR skill added with the library's defaults keeps working through the service.

    The library entry keeps its FULL_SIMPLEX default while the certificate holds MDN_WX.
    Building the request used to take the region type from the entry and the region from the
    certificate, and raised; both now come from the certificate.
    """
    library = SkillLibrary()
    certificate = _add_cvar_skill(library, region_arguments=False)
    alpha = np.asarray(certificate.mdn_alpha)
    assert library.get_skill("cvar_only").weight_region_type == "FULL_SIMPLEX"
    assert certificate.weight_region_type == "MDN_WX"

    rechecked = library.query_admissible(current_weight=np.asarray([0.8, 0.2]), mdn_alpha=alpha, cvar_confidence=0.1)
    assert [entry.skill_id for entry in rechecked] == ["cvar_only"]

    audit_path = tmp_path / "default_arguments.jsonl"
    service = SubRepOmegaRecommendationService(
        OmegaRecommendationAdapter(SyntheticOmegaBackend(), JsonlAuditStore(audit_path))
    )
    outcome = service.recommend_from_library(**_cvar_arguments(library), mdn_alpha=alpha, cvar_confidence=0.1)

    assert outcome.status == "accepted"
    assert outcome.selected_skill_id == "cvar_only"
    evidence = json.loads(audit_path.read_text(encoding="utf-8"))["request"][
        "audit_only_certificate_evidence"
    ]["skills"]["cvar_only"]
    assert evidence["gate_type"] == "CVAR"
    assert evidence["weight_region_type"] == "MDN_WX"
    assert evidence["mdn_alpha"] == list(certificate.mdn_alpha)
    assert evidence["cvar_value"] == evidence["certificate_admission_margin"] == certificate.cvar_value


def test_a_library_cvar_skill_needs_the_current_distribution(tmp_path):
    library = SkillLibrary()
    _add_cvar_skill(library)
    with pytest.raises(ValueError, match="requires the current mdn_alpha"):
        _service(tmp_path).build_request_from_library(**_cvar_arguments(library))


def test_a_library_cvar_skill_is_explained_end_to_end(tmp_path):
    library = SkillLibrary()
    certificate = _add_cvar_skill(library)
    audit_path = tmp_path / "cvar.jsonl"
    service = SubRepOmegaRecommendationService(
        OmegaRecommendationAdapter(SyntheticOmegaBackend(), JsonlAuditStore(audit_path))
    )

    outcome = service.recommend_from_library(
        **_cvar_arguments(library), mdn_alpha=np.asarray(certificate.mdn_alpha)
    )

    assert outcome.status == "accepted"
    assert outcome.selected_skill_id == "cvar_only"
    assert "cvar_only was admitted by CVaR" in outcome.explanation
    record = json.loads(audit_path.read_text(encoding="utf-8"))
    evidence = record["request"]["audit_only_certificate_evidence"]["skills"]["cvar_only"]
    assert evidence["gate_type"] == "CVAR"
    assert evidence["cvar_value"] == evidence["certificate_admission_margin"] == certificate.cvar_value


def test_request_carries_each_admitted_skill_certificate_record():
    scenario = next(item for item in predefined_scenarios() if item.name == "excluded_skill")
    request = SubRepOmegaRecommendationService(adapter=None).build_request_from_library(
        **{
            **scenario.service_arguments(),
            "user_requirements": {"priority": "safety first"},
            "assumptions": {"terrain": "flat"},
        },
        evidence_label="SYNTHETIC",
    )

    context = request.to_dict()["context"]
    record = context["certificate_records"]["skill_safety"]

    assert record["environment"] == "synthetic_recommendation_review"
    assert record["baseline_id"] == "synthetic_baseline"
    assert (record["seed"], record["gamma"], record["episode_length"]) == (2026, 1.0, 1)
    # The operator-excluded skill was never admitted, so it has no record here.
    assert set(context["certificate_records"]) == {"skill_safety"}
    assert context["user_requirements"] == {"priority": "safety first"}
    assert context["assumptions"] == {"terrain": "flat"}


def test_a_cvar_skill_takes_its_region_and_cvar_evidence_from_its_certificate():
    from certification.cvar_test import CVaRGate
    from integration.omegaclaw.service import _skill_evidence
    from library.skill_metadata import SkillEntry

    alpha, delta_n = (1000.0, 1.0), (1.0, -1.0)
    value = CVaRGate(confidence=0.1, n_samples=1000).get_cvar(0.0, np.array(delta_n), np.array(alpha), seed=7)
    certificate = Certificate(
        skill_id="tradeoff", gate_type="CVAR", delta_r=0.0, delta_n=delta_n, admission_margin=value,
        epsilon=0.0, timestamp="2026-12-13T00:00:00+00:00", seed=0, gamma=1.0, baseline_id="noop",
        environment="test", episode_length=1, version="1", weight_region_type="MDN_WX",
        certification_context=(0.1, 0.2), mdn_alpha=alpha, wx_support_directions=((1.0, 0.0), (0.0, 1.0)),
        wx_support_values=(1.0, 1.0), cvar_value=value, cvar_confidence=0.1, cvar_samples=1000,
        cvar_seed=7, base_margin=-1.0,
    )
    # Added without its region arguments, the library entry keeps the FULL_SIMPLEX default.
    entry = SkillEntry(skill_id="tradeoff", gate_type="CVAR", certificate=certificate)

    skill = _skill_evidence(
        entry=entry, objective_ids=("first", "second"), weights=np.array([0.9, 0.1]), evidence_label="SYNTHETIC"
    )

    assert skill.weight_region_type == "MDN_WX"
    assert skill.weight_region.mdn_alpha == alpha
    assert skill.cvar_evidence.cvar_value == value
    assert skill.cvar_evidence.cvar_confidence == 0.1
    assert (skill.cvar_evidence.cvar_samples, skill.cvar_evidence.cvar_seed) == (1000, 7)
    assert skill.cvar_evidence.base_margin == -1.0


_CVAR_DELTA_R, _CVAR_DELTA_N, _CVAR_SAMPLES, _CVAR_SEED = 0.1, (0.6, -0.4), 200, 11


def _cvar_value(alpha, confidence):
    from certification.cvar_test import CVaRGate

    return CVaRGate(confidence=confidence, n_samples=_CVAR_SAMPLES).get_cvar(
        _CVAR_DELTA_R, np.asarray(_CVAR_DELTA_N), np.asarray(alpha), seed=_CVAR_SEED
    )


def test_a_cvar_skill_is_rechecked_under_the_current_mdn_alpha(tmp_path):
    library = SkillLibrary()
    _add_cvar_skill(library)
    current = (2.0, 8.0)
    assert _cvar_value(current, 0.1) < 0.0

    request = _service(tmp_path).build_request_from_library(
        **_cvar_arguments(library), mdn_alpha=np.asarray(current)
    )

    assert request.admitted_skills == ()
    (exclusion,) = request.exclusions
    assert (exclusion.skill_id, exclusion.reason_code) == ("cvar_only", "NOT_RUNTIME_ADMISSIBLE")


def test_a_cvar_skill_is_rechecked_at_the_current_tail_level(tmp_path):
    current = (5.0, 5.0)
    assert _cvar_value(current, 0.1) < 0.0 <= _cvar_value(current, 1.0)
    library = SkillLibrary()
    _add_cvar_skill(library)
    service = _service(tmp_path)

    strict = service.build_request_from_library(
        **_cvar_arguments(library), mdn_alpha=np.asarray(current), cvar_confidence=0.1
    )
    whole = service.build_request_from_library(
        **_cvar_arguments(library), mdn_alpha=np.asarray(current), cvar_confidence=1.0
    )

    assert strict.admitted_skills == ()
    assert [skill.skill_id for skill in whole.admitted_skills] == ["cvar_only"]
