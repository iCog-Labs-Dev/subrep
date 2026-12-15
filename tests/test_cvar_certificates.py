"""CVAR certificates: a skill CVaR admitted after the base gate failed, stored and checked again.

The certificate carries the evidence its CVaR value was computed from (the
MDN's Dirichlet, the tail level, the sample count and seed), so the skill
library can compute it again exactly, and keeps the base gate's failing margin.
"""

from __future__ import annotations

import numpy as np
import pytest

from certification.certificate_schema import Certificate
from certification.cvar_test import CVaRGate
from library.skill_library import SkillLibrary

DELTA_R = 0.0
DELTA_N = (1.0, -1.0)  # full-simplex PDS margin -1: the base gate fails
ALPHA = (1000.0, 1.0)  # weight almost all on the first objective
CONFIDENCE, SAMPLES, SEED = 0.1, 1000, 7


def _value(alpha=ALPHA, seed=SEED, confidence=CONFIDENCE):
    return CVaRGate(confidence=confidence, n_samples=SAMPLES).get_cvar(DELTA_R, np.array(DELTA_N), np.array(alpha), seed=seed)


def _certificate(**overrides) -> Certificate:
    value = _value()
    fields = dict(
        skill_id="tradeoff",
        gate_type="CVAR",
        delta_r=DELTA_R,
        delta_n=DELTA_N,
        admission_margin=value,
        epsilon=0.0,
        timestamp="2026-12-13T00:00:00+00:00",
        seed=0,
        gamma=1.0,
        baseline_id="noop",
        environment="test",
        episode_length=1,
        version="1",
        weight_region_type="MDN_WX",
        certification_context=(0.1, 0.2),
        mdn_alpha=ALPHA,
        wx_support_directions=((1.0, 0.0), (0.0, 1.0)),
        wx_support_values=(1.0, 1.0),
        cvar_value=value,
        cvar_confidence=CONFIDENCE,
        cvar_samples=SAMPLES,
        cvar_seed=SEED,
        base_margin=-1.0,
    )
    fields.update(overrides)
    return Certificate(**fields)


def _pds_certificate() -> Certificate:
    return Certificate(
        skill_id="safe", gate_type="PDS", delta_r=1.0, delta_n=(0.5, 0.5), admission_margin=1.5, epsilon=0.1,
        timestamp="2026-12-13T00:00:00+00:00", seed=0, gamma=1.0, baseline_id="noop", environment="test",
        episode_length=1, version="1",
    )


def _add(library: SkillLibrary, certificate: Certificate) -> bool:
    return library.add_skill(
        certificate.skill_id, certificate, policy=lambda obs: 0,
        weight_region_type=certificate.weight_region_type,
        certification_context=certificate.certification_context, mdn_alpha=certificate.mdn_alpha,
        wx_support_directions=certificate.wx_support_directions, wx_support_values=certificate.wx_support_values,
    )


def test_a_seed_makes_cvar_reproducible():
    import torch

    assert _value() == _value(), "the same seed gives the same value"
    assert _value(seed=SEED) != _value(seed=SEED + 1)
    state = torch.random.get_rng_state()
    _value()
    assert torch.equal(state, torch.random.get_rng_state()), "a seeded draw leaves the global RNG untouched"
    torch.manual_seed(0)
    unseeded = CVaRGate(confidence=CONFIDENCE, n_samples=SAMPLES).get_cvar(DELTA_R, np.array(DELTA_N), np.array(ALPHA))
    torch.manual_seed(0)
    assert unseeded == CVaRGate(confidence=CONFIDENCE, n_samples=SAMPLES).get_cvar(
        DELTA_R, np.array(DELTA_N), np.array(ALPHA)), "without a seed: the global RNG, as before"


def test_a_cvar_certificate_needs_its_evidence():
    certificate = _certificate()
    assert certificate.gate_type == "CVAR" and certificate.admission_margin >= 0.0
    for field, value, message in (
        ("cvar_value", None, "must have"),
        ("cvar_seed", None, "must have"),
        ("cvar_confidence", 1.5, r"\(0, 1\]"),
        ("cvar_samples", 5, ">= 10"),
        ("cvar_seed", -1, ">= 0"),
        ("admission_margin", 0.123, "must equal its cvar_value"),
    ):
        with pytest.raises(ValueError, match=message):
            _certificate(**{field: value})
    with pytest.raises(ValueError, match="MDN_WX"):
        _certificate(weight_region_type="FULL_SIMPLEX", certification_context=None, mdn_alpha=None,
                     wx_support_directions=None, wx_support_values=None)
    with pytest.raises(ValueError, match="must have cvar_value == None"):
        Certificate.from_dict({**_pds_certificate().to_dict(), "cvar_value": 1.0})


def test_other_certificates_serialise_as_before():
    data = _pds_certificate().to_dict()
    assert not {"cvar_value", "cvar_confidence", "cvar_samples", "cvar_seed", "base_margin"} & set(data)
    assert Certificate.from_dict(data) == _pds_certificate(), "an old certificate dict still loads"


def test_a_cvar_certificate_round_trips_and_re_verifies(tmp_path):
    certificate = _certificate()
    assert Certificate.from_dict(certificate.to_dict()) == certificate

    library = SkillLibrary(save_path=str(tmp_path / "library.json"))
    assert _add(library, certificate) is True
    assert [s.skill_id for s in library.query_by_gate_type("CVAR")] == ["tradeoff"]
    library.save()
    reloaded = SkillLibrary(save_path=str(tmp_path / "library.json"))
    reloaded.load()
    entry = reloaded.get_skill("tradeoff")
    assert entry is not None and entry.certificate == certificate
    assert entry.admission_margin == certificate.cvar_value


def test_a_tampered_cvar_certificate_is_refused():
    library = SkillLibrary()
    tampered_value = _value() + 0.5
    assert _add(library, _certificate(cvar_value=tampered_value, admission_margin=tampered_value)) is False
    assert _add(library, _certificate(cvar_seed=SEED + 1)) is False, "a different seed gives a different value"
    assert library.count() == 0


def test_a_cvar_entry_needs_the_current_distribution():
    library = SkillLibrary()
    assert _add(library, _certificate()) is True
    w = np.array([0.5, 0.5])
    with pytest.raises(ValueError, match="mdn_alpha"):
        library.query_admissible(w)
    assert [s.skill_id for s in library.query_admissible(w, mdn_alpha=np.array(ALPHA))] == ["tradeoff"]
    assert library.query_admissible(w, mdn_alpha=np.array((1.0, 1000.0))) == [], \
        "with the weight on the losing objective, CVaR is negative"
    with pytest.warns(DeprecationWarning):
        assert library.query_by_weights([0.5, 0.5]) == [], "a CVAR certificate is not a per-weight claim"


def test_cvar_certificates_store_and_query_in_metta(tmp_path):
    pytest.importorskip("hyperon")
    from certification.metta_storage import CertificateStore

    store = CertificateStore()
    assert store.add(_certificate()) and store.add(_pds_certificate())
    path = tmp_path / "certificates.metta"
    store.save_to_file(path)
    loaded = CertificateStore()
    loaded.load_from_file(path)
    (cvar,) = loaded.query_by_gate_type("CVAR")
    assert cvar == _certificate()
    assert [c.skill_id for c in loaded.query_by_weights([0.5, 0.5])] == ["safe"]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert "cvar_value" in next(line for line in lines if '"tradeoff"' in line)
    assert "cvar_value" not in next(line for line in lines if '"safe"' in line), "other certificates as before"
