"""The runtime pipeline's options for an MDN conditioned on more than the certificate key.

`mdn_context` feeds the MDN in place of the key, `pds_over_mdn_support`
certifies PDS over the MDN's own support region, and `record_gate_verdicts`
records each gate's verdict. All are off by default.

The MDN here is a stub whose concentration and support are the first four
numbers of its input, so every case is exact.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from generator.mdn import MotiveDecompositionNetwork
from utils.mdn_contracts import CandidateSkillRecord
from utils.mdn_runtime_pipeline import RuntimeCertificationPipeline, RuntimePipelineConfig
from utils.support_geometry import worst_case_over_support_region
from utils.weight_set_store import WeightSetStore

KEY = np.array([0.1] * 8, dtype=np.float32)
UNIFORM = np.array([0.5, 0.5], dtype=np.float32)


class StubMdn:
    """Concentration = input[0:2], support = input[2:4]; remembers every input."""

    device = "cpu"

    def __init__(self) -> None:
        self.inputs: list[np.ndarray] = []

    def forward_inference(self, context):
        x = context.detach().cpu().numpy().reshape(-1)
        self.inputs.append(x.copy())
        return torch.tensor(x[0:2]), torch.tensor(x[2:4])


def _mdn_input(alpha, support) -> np.ndarray:
    return np.array([*alpha, *support], dtype=np.float32)


def _pipeline(model=None, **options) -> RuntimeCertificationPipeline:
    return RuntimeCertificationPipeline(
        model=model or StubMdn(),
        weight_store=WeightSetStore(num_objectives=2),
        config=RuntimePipelineConfig(gate_type="PDS", train_support_after_certify=False, **options),
    )


def _candidate(skill_id, delta_r, delta_n, epsilon=0.0) -> CandidateSkillRecord:
    return CandidateSkillRecord(
        skill_id=skill_id,
        delta_r=float(delta_r),
        delta_n=tuple(float(v) for v in delta_n),
        is_certified=False,
        gate_type="PDS",
        epsilon=epsilon,
    )


def _certify(pipeline, candidates, mdn_context=None):
    torch.manual_seed(0)
    return pipeline.certify_candidate_skills(
        context=KEY,
        candidate_skills=list(candidates),
        baseline_stats={},
        weights_used=UNIFORM,
        mdn_context=mdn_context,
    )


# A skill that gains on Safety and loses as much on Fuel: over the full
# simplex its worst case is -1, so PDS at epsilon 0 rejects it.
TRADEOFF = (0.0, (1.0, -1.0))


def test_mdn_context_feeds_the_model_and_not_the_key():
    model = StubMdn()
    pipeline = _pipeline(model, use_cvar=True)
    mdn_input = _mdn_input((5.0, 5.0), (1.0, 1.0))
    (record,) = _certify(pipeline, [_candidate("safe", 1.0, (0.5, 0.5))], mdn_context=mdn_input)

    assert record.is_certified
    assert model.inputs and all(np.array_equal(x, mdn_input) for x in model.inputs)
    result = pipeline.get_certification_result(context=KEY, skill_id="safe")
    assert result is not None, "the certificate is keyed by the context, not the MDN input"
    assert result.certification_context == tuple(float(v) for v in mdn_input)
    assert result.mdn_alpha == (5.0, 5.0)


def test_without_the_new_options_nothing_changes():
    torch.manual_seed(0)
    model = MotiveDecompositionNetwork(input_dim=8, num_objectives=2)
    plain = _pipeline(model, use_cvar=True)
    candidates = [_candidate("a", 0.0, (0.3, -0.2), 0.1), _candidate("b", 1.0, (0.5, 0.5))]

    first = _certify(plain, candidates)
    second = _certify(_pipeline(model, use_cvar=True), candidates, mdn_context=KEY)

    assert [r.is_certified for r in first] == [r.is_certified for r in second]
    assert [r.admission_margin for r in first] == [r.admission_margin for r in second]
    assert all("gate_verdicts" not in r.metadata for r in first)
    result = plain.get_certification_result(context=KEY, skill_id="b")
    assert result.gate_verdicts is None
    assert RuntimePipelineConfig().pds_over_mdn_support is False
    assert RuntimePipelineConfig().record_gate_verdicts is False


def test_pds_over_the_mdn_support():
    narrow = _mdn_input((1.0, 1.0), (1.0, 0.2))
    (full,) = _certify(_pipeline(), [_candidate("t", *TRADEOFF)], mdn_context=narrow)
    assert full.is_certified is False, "over the full simplex the worst case is -1"

    (region,) = _certify(
        _pipeline(pds_over_mdn_support=True), [_candidate("t", *TRADEOFF)], mdn_context=narrow
    )
    assert region.is_certified is True, "with w_fuel <= 0.2 the worst case is 0.8 - 0.2"
    expected = TRADEOFF[0] + worst_case_over_support_region(
        np.array(TRADEOFF[1]), np.array([1.0, 0.2], dtype=np.float32)
    )
    assert region.admission_margin == pytest.approx(expected)
    assert region.admission_margin == pytest.approx(0.6, abs=1e-6)


def test_the_whole_simplex_region_matches_full_simplex_pds():
    whole = _mdn_input((1.0, 1.0), (1.0, 1.0))
    candidates = [
        _candidate("t", *TRADEOFF, epsilon=0.5),
        _candidate("u", *TRADEOFF, epsilon=1.0),
        _candidate("v", 0.2, (0.1, -0.1)),
    ]
    full = _certify(_pipeline(), candidates, mdn_context=whole)
    region = _certify(_pipeline(pds_over_mdn_support=True), candidates, mdn_context=whole)
    assert [r.is_certified for r in region] == [r.is_certified for r in full] == [False, True, True]
    for a, b in zip(region, full):
        if b.is_certified:
            assert a.admission_margin == pytest.approx(b.admission_margin, abs=1e-6)


def test_the_certificate_records_the_mdn_region():
    pipeline = _pipeline(pds_over_mdn_support=True)
    _certify(pipeline, [_candidate("t", *TRADEOFF)], mdn_context=_mdn_input((2.0, 3.0), (1.0, 0.2)))
    result = pipeline.get_certification_result(context=KEY, skill_id="t")
    assert result.weight_region_type == "MDN_WX"
    assert result.wx_support_values == pytest.approx((1.0, 0.2))
    assert result.wx_support_directions == ((1.0, 0.0), (0.0, 1.0))
    assert result.mdn_alpha == (2.0, 3.0)


def test_pds_over_the_mdn_support_needs_the_pds_gate():
    with pytest.raises(ValueError, match="gate_type 'PDS'"):
        RuntimePipelineConfig(gate_type="CDS", pds_over_mdn_support=True)


def test_the_admitting_gate_is_recorded():
    """Concentration all on Safety: CVaR scores a skill by its Safety change alone."""
    pipeline = _pipeline(use_cvar=True, record_gate_verdicts=True)
    on_safety = _mdn_input((1000.0, 1.0), (1.0, 1.0))
    both, cvar_only, pds_only, neither = _certify(
        pipeline,
        [
            _candidate("both", 1.0, (0.5, 0.5)),
            _candidate("cvar_only", *TRADEOFF),
            _candidate("pds_only", 0.0, (-0.05, 0.0), epsilon=0.1),
            _candidate("neither", 0.0, (-1.0, -1.0)),
        ],
        mdn_context=on_safety,
    )
    assert both.metadata["gate_verdicts"] == {"pds": True, "cvar": True}
    assert cvar_only.metadata["gate_verdicts"] == {"pds": False, "cvar": True}
    assert pds_only.metadata["gate_verdicts"] == {"pds": True, "cvar": False}
    assert neither.metadata["gate_verdicts"] == {"pds": False, "cvar": False}
    assert [r.is_certified for r in (both, cvar_only, pds_only, neither)] == [True, True, True, False]
    stored = pipeline.get_certification_result(context=KEY, skill_id="cvar_only")
    assert dict(stored.gate_verdicts) == {"pds": False, "cvar": True}
    # A CVaR-only admission reports its CVaR value as the margin and keeps
    # the failing PDS margin as evidence.
    assert stored.admission_route == "CVAR"
    assert cvar_only.admission_margin == pytest.approx(stored.cvar_value) and stored.cvar_value >= 0.0
    assert stored.base_margin == pytest.approx(-1.0)
    assert cvar_only.metadata["admission_route"] == "CVAR"
    assert both.metadata["admission_route"] == "PDS" and pds_only.metadata["admission_route"] == "PDS"
    assert "admission_route" not in neither.metadata

    # Reused from the store on the next call, with the same verdicts.
    (again,) = _certify(pipeline, [_candidate("cvar_only", *TRADEOFF)], mdn_context=on_safety)
    assert again.metadata["gate_verdicts"] == {"pds": False, "cvar": True}


def test_a_changed_concentration_rechecks_a_stored_certificate():
    pipeline = _pipeline(use_cvar=True)
    (first,) = _certify(
        pipeline, [_candidate("t", *TRADEOFF)], mdn_context=_mdn_input((1000.0, 1.0), (1.0, 1.0))
    )
    assert first.is_certified is True, "CVaR admits it when the weight is all on Safety"
    (second,) = _certify(
        pipeline, [_candidate("t", *TRADEOFF)], mdn_context=_mdn_input((1.0, 1000.0), (1.0, 1.0))
    )
    assert second.is_certified is False, "the same key with the weight on Fuel must not reuse it"


def test_a_changed_region_rechecks_a_stored_certificate():
    pipeline = _pipeline(pds_over_mdn_support=True)
    (first,) = _certify(
        pipeline, [_candidate("t", *TRADEOFF)], mdn_context=_mdn_input((1.0, 1.0), (1.0, 0.2))
    )
    assert first.is_certified is True
    (second,) = _certify(
        pipeline, [_candidate("t", *TRADEOFF)], mdn_context=_mdn_input((1.0, 1.0), (1.0, 1.0))
    )
    assert second.is_certified is False


def test_certify_skill_takes_the_mdn_context_too():
    model = StubMdn()
    pipeline = _pipeline(model, pds_over_mdn_support=True, record_gate_verdicts=True)
    result = pipeline.certify_skill(
        context=KEY,
        skill_id="t",
        skill_payoff=1.0,
        skill_motives=np.array([1.5, -0.5], dtype=np.float32),
        baseline_stats={"baseline_payoff": 1.0, "baseline_motives": np.array([0.5, 0.5], dtype=np.float32)},
        epsilon=0.0,
        mdn_context=_mdn_input((1.0, 1.0), (1.0, 0.2)),
    )
    assert result.is_certified is True
    assert dict(result.gate_verdicts) == {"pds": True}
    assert result.weight_region_type == "MDN_WX"


# ---------------------------------------------------------------------------
# Full-simplex checks hold on every call. Without the option, a context seen
# before is checked against the weights already certified there; with it, the
# base gate always checks every weighting.
# ---------------------------------------------------------------------------

GOOD = ("good", 1.0, (0.5, 0.5))
FUEL_HEAVY = np.array([0.9, 0.1], dtype=np.float32)


def _full(**options) -> RuntimeCertificationPipeline:
    return _pipeline(pds_over_full_simplex=True, **options)


def _certify_at(pipeline, candidates, weights=FUEL_HEAVY, mdn_context=None):
    torch.manual_seed(0)
    return pipeline.certify_candidate_skills(
        context=KEY, candidate_skills=list(candidates), baseline_stats={},
        weights_used=weights, mdn_context=mdn_context,
    )


def test_the_default_still_uses_the_recorded_weights():
    """Today's behaviour, kept as the default: the second call checks only the recorded weight."""
    pipeline = _pipeline()
    first = _certify_at(pipeline, [_candidate(*GOOD), _candidate("tradeoff", *TRADEOFF)])
    assert [r.is_certified for r in first] == [True, False]
    (second,) = _certify_at(pipeline, [_candidate("tradeoff", *TRADEOFF)])
    assert second.is_certified is True


def test_full_simplex_checks_ignore_recorded_weights_on_repeated_calls():
    pipeline = _full()
    first = _certify_at(pipeline, [_candidate(*GOOD), _candidate("tradeoff", *TRADEOFF)])
    assert [r.is_certified for r in first] == [True, False]
    for _ in range(3):
        (again,) = _certify_at(pipeline, [_candidate("tradeoff", *TRADEOFF)])
        assert again.is_certified is False, "same outcomes, same budget: still rejected"


def test_full_simplex_checks_ignore_recorded_weights_within_a_batch():
    pipeline = _full()
    _certify_at(pipeline, [_candidate(*GOOD)])
    records = _certify_at(pipeline, [_candidate("good_2", 1.0, (0.4, 0.4)), _candidate("tradeoff", *TRADEOFF)])
    assert [r.is_certified for r in records] == [True, False]


def test_full_simplex_recheck_after_a_budget_change():
    pipeline = _full()
    (first,) = _certify_at(pipeline, [_candidate("near", 0.0, (0.2, -0.3), epsilon=0.5)])
    assert first.is_certified is True
    _certify_at(pipeline, [_candidate(*GOOD)])  # records another weight for this start
    (rechecked,) = _certify_at(pipeline, [_candidate("near", 0.0, (0.2, -0.3), epsilon=0.25)])
    assert rechecked.is_certified is False
    assert rechecked.admission_margin == pytest.approx(0.0 - 0.3 + 0.25)


def test_the_single_skill_path_checks_the_full_simplex_too():
    pipeline = _full()
    stats = {"baseline_payoff": 0.0, "baseline_motives": np.array([0.0, 0.0], dtype=np.float32)}
    kwargs = dict(context=KEY, baseline_stats=stats, weights_used=FUEL_HEAVY, epsilon=0.0)
    assert pipeline.certify_skill(skill_id="good", skill_payoff=1.0,
                                  skill_motives=np.array([0.5, 0.5], dtype=np.float32), **kwargs).is_certified
    result = pipeline.certify_skill(skill_id="tradeoff", skill_payoff=0.0,
                                    skill_motives=np.array([1.0, -1.0], dtype=np.float32), **kwargs)
    assert result.is_certified is False


def test_full_simplex_and_mdn_support_cannot_both_be_set():
    with pytest.raises(ValueError, match="at most one"):
        RuntimePipelineConfig(gate_type="PDS", pds_over_full_simplex=True, pds_over_mdn_support=True)


# ---------------------------------------------------------------------------
# A CVaR-only approval becomes a certificate that can be checked again.
# ---------------------------------------------------------------------------

ON_SAFETY = _mdn_input((1000.0, 1.0), (1.0, 1.0))


def _cvar_approval(**options):
    pipeline = _pipeline(use_cvar=True, record_gate_verdicts=True, cvar_seed=7, **options)
    _certify_at(pipeline, [_candidate("tradeoff", *TRADEOFF)], mdn_context=ON_SAFETY)
    return pipeline.get_certification_result(context=KEY, skill_id="tradeoff")


def _certificate(result):
    from certification.certificate_schema import Certificate
    from utils.mdn_runtime_pipeline import certification_result_to_certificate_kwargs

    return Certificate(**certification_result_to_certificate_kwargs(
        result, timestamp="2026-12-13T00:00:00+00:00", seed=0, gamma=1.0, baseline_id="noop",
        environment="test", episode_length=1, version="1",
    ))


def test_a_cvar_only_approval_records_its_route_and_evidence():
    result = _cvar_approval()
    assert result.is_certified and result.admission_route == "CVAR"
    assert result.admission_margin == result.cvar_value >= 0.0
    assert result.base_margin == pytest.approx(-1.0)
    assert isinstance(result.cvar_seed, int) and result.cvar_samples == 1000
    assert _cvar_approval().cvar_value == result.cvar_value, "the same seed gives the same value"


def test_a_cvar_only_approval_becomes_a_certificate():
    certificate = _certificate(_cvar_approval())
    assert certificate.gate_type == "CVAR"
    assert certificate.admission_margin == certificate.cvar_value >= 0.0
    assert certificate.base_margin == pytest.approx(-1.0)
    assert certificate.weight_region_type == "MDN_WX" and certificate.mdn_alpha == (1000.0, 1.0)


def test_pds_certificates_are_unchanged_by_route_recording():
    pipeline = _pipeline(use_cvar=True, record_gate_verdicts=True, cvar_seed=7)
    _certify_at(pipeline, [_candidate(*GOOD)], mdn_context=ON_SAFETY)
    result = pipeline.get_certification_result(context=KEY, skill_id="good")
    assert result.admission_route == "PDS"
    certificate = _certificate(result)
    assert certificate.gate_type == "PDS" and certificate.cvar_value is None
    assert not {"cvar_value", "cvar_seed"} & set(certificate.to_dict())
