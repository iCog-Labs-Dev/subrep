"""
Certification Gates Validation Tests.

Verifies CDS and PDS admission gates work correctly for:
- Universally beneficial skills (pass CDS)
- Harmful skills (fail CDS)
- Trade-off skills (pass PDS within ε bounds)

Reference: SubRep Paper Section 3.2 (Definitions 1 & 2)
"""

import numpy as np
import pytest
from certification.gate import AdmissionGate
from certification.cds_test import CDSGate
from certification.certificate_schema import Certificate
from certification.cvar_test import CVaRGate, outcome_cvar
from certification.pds_test import PDSGate
from utils.cone_utils import (  
    validate_simplex_weights,
    compute_support_function,
    compute_worst_case_motive,
    normalize_weights,
)
from utils.weight_set_store import WeightSet

# ============================================================================
# CDS Gate Tests
# ============================================================================

def test_cds_universally_beneficial_skill_passes():
    """Skill that improves all motives should pass CDS."""
    gate = CDSGate()
    delta_r = 0.5
    delta_n = np.array([0.3, 0.2])  # Both motives improve
    
    assert gate.admit(delta_r, delta_n) is True
    assert gate.get_admission_margin(delta_r, delta_n) > 0

def test_cds_harmful_skill_fails():
    """Skill that worsens payoff should fail CDS."""
    gate = CDSGate()
    delta_r = -0.5
    delta_n = np.array([0.1, 0.1])
    
    assert gate.admit(delta_r, delta_n) is False
    assert gate.get_admission_margin(delta_r, delta_n) < 0

def test_cds_trade_off_within_budget_fails():
    """CDS does not allow trade-offs (ε=0)."""
    gate = CDSGate()
    delta_r = 0.5
    delta_n = np.array([0.8, -0.6])  # Fuel worsens by 0.6
    
    # Δr + min(Δn) = 0.5 + (-0.6) = -0.1 < 0 → Fail
    assert gate.admit(delta_r, delta_n) is False

def test_cds_boundary_case():
    """Skill exactly at boundary (margin=0) should pass."""
    gate = CDSGate()
    delta_r = 0.5
    delta_n = np.array([0.5, -0.5])  # min = -0.5
    
    # Δr + min(Δn) = 0.5 + (-0.5) = 0.0 → Pass (≥ 0)
    assert gate.admit(delta_r, delta_n) is True
    assert np.isclose(gate.get_admission_margin(delta_r, delta_n), 0.0)

# ============================================================================
# PDS Gate Tests
# ============================================================================

def test_pds_trade_off_within_epsilon_passes():
    """Skill with trade-off within ε budget should pass PDS."""
    gate = PDSGate(epsilon=0.1)
    delta_r = 0.5
    delta_n = np.array([0.8, -0.6])  # Fuel worsens by 0.6
    
    # Δr + min(Δn) = 0.5 + (-0.6) = -0.1 ≥ -0.1 → Pass
    assert gate.admit(delta_r, delta_n) is True
    assert gate.get_admission_margin(delta_r, delta_n) >= 0

def test_pds_trade_off_exceeds_epsilon_fails():
    """Skill with trade-off exceeding ε budget should fail PDS."""
    gate = PDSGate(epsilon=0.1)
    delta_r = 0.5
    delta_n = np.array([0.8, -0.7])  # Fuel worsens by 0.7
    
    # Δr + min(Δn) = 0.5 + (-0.7) = -0.2 < -0.1 → Fail
    assert gate.admit(delta_r, delta_n) is False
    assert gate.get_admission_margin(delta_r, delta_n) < 0

def test_pds_zero_epsilon_equals_cds():
    """PDS with ε=0 should behave identically to CDS."""
    cds_gate = CDSGate()
    pds_gate = PDSGate(epsilon=0.0)
    
    test_cases = [
        (0.5, np.array([0.3, 0.2])),
        (-0.5, np.array([0.1, 0.1])),
        (0.5, np.array([0.8, -0.6])),
    ]
    
    for delta_r, delta_n in test_cases:
        assert cds_gate.admit(delta_r, delta_n) == pds_gate.admit(delta_r, delta_n)

def test_pds_custom_epsilon():
    """PDS should respect custom epsilon values."""
    gate_small = PDSGate(epsilon=0.05)
    gate_large = PDSGate(epsilon=0.2)
    
    delta_r = 0.5
    delta_n = np.array([0.8, -0.6])  # Δr + min(Δn) = -0.1
    
    # -0.1 < -0.05 → Fail for small epsilon
    assert gate_small.admit(delta_r, delta_n) is False
    # -0.1 ≥ -0.2 → Pass for large epsilon
    assert gate_large.admit(delta_r, delta_n) is True

# ============================================================================
# Input Validation Tests
# ============================================================================

def test_gate_rejects_invalid_delta_r_type():
    """Gates should reject non-scalar delta_r."""
    gate = CDSGate()
    
    with pytest.raises(ValueError):
        gate.admit([0.5], np.array([0.1, 0.2]))

def test_gate_rejects_invalid_delta_n_shape():
    """Gates should reject non-1D delta_n."""
    gate = CDSGate()
    
    with pytest.raises(ValueError):
        gate.admit(0.5, np.array([[0.1, 0.2]]))

def test_gate_rejects_infinite_values():
    """Gates should reject infinite inputs."""
    gate = CDSGate()
    
    with pytest.raises(ValueError):
        gate.admit(np.inf, np.array([0.1, 0.2]))
    
    with pytest.raises(ValueError):
        gate.admit(0.5, np.array([np.inf, 0.2]))

# ============================================================================
# Cone Utilities Tests
# ============================================================================

def test_validate_simplex_weights_valid():
    """Valid simplex weights should pass validation."""
    weights = np.array([0.5, 0.5])
    assert validate_simplex_weights(weights) is True
    
    weights = np.array([1.0, 0.0, 0.0])
    assert validate_simplex_weights(weights) is True

def test_validate_simplex_weights_invalid_sum():
    """Weights not summing to 1 should fail validation."""
    weights = np.array([0.3, 0.3])  # Sum = 0.6
    assert validate_simplex_weights(weights) is False

def test_validate_simplex_weights_invalid_negative():
    """Negative weights should fail validation."""
    weights = np.array([1.5, -0.5])
    assert validate_simplex_weights(weights) is False

def test_validate_simplex_weights_invalid_non_array():
    """Non-array weights should fail validation."""
    weights = [0.5, 0.5]
    assert validate_simplex_weights(weights) is False

def test_validate_simplex_weights_invalid_rank():
    """Non-1D arrays should fail validation."""
    weights = np.array([[0.5, 0.5]])
    assert validate_simplex_weights(weights) is False

def test_compute_support_function():
    """Support function for simplex should return max component."""
    u = np.array([0.3, 0.7, 0.5])
    assert np.isclose(compute_support_function(u), 0.7)

def test_compute_worst_case_motive():
    """Worst-case motive should return min component."""
    delta_n = np.array([0.3, -0.5, 0.2])
    assert np.isclose(compute_worst_case_motive(delta_n), -0.5)

def test_normalize_weights():
    """Normalization should produce valid simplex weights."""
    weights = np.array([2.0, 1.0, 1.0])
    normalized = normalize_weights(weights)
    
    assert validate_simplex_weights(normalized) is True
    assert np.all(normalized >= 0)
    assert np.isclose(np.sum(normalized), 1.0)

def test_normalize_zero_weights():
    """Zero weights should normalize to uniform distribution."""
    weights = np.array([0.0, 0.0, 0.0])
    normalized = normalize_weights(weights)
    
    expected = np.array([1/3, 1/3, 1/3])
    assert np.allclose(normalized, expected)

# ============================================================================
# Gate Type Identification Tests
# ============================================================================

def test_gate_type_identifiers():
    """Gates should return correct type identifiers."""
    cds_gate = CDSGate()
    pds_gate = PDSGate()
    
    assert cds_gate.get_gate_type() == "CDS"
    assert pds_gate.get_gate_type() == "PDS"

# ============================================================================
# Integration Test: Full Certification Flow
# ============================================================================

def test_full_certification_flow():
    """Test complete certification workflow with multiple skills."""
    cds_gate = CDSGate()
    pds_gate = PDSGate(epsilon=0.1)
    
    # Skill 1: Universally beneficial (should pass both)
    skill1_r, skill1_n = 0.8, np.array([0.5, 0.3])
    assert cds_gate.admit(skill1_r, skill1_n) is True
    assert pds_gate.admit(skill1_r, skill1_n) is True
    
    # Skill 2: Harmful (should fail both)
    skill2_r, skill2_n = -0.3, np.array([-0.1, -0.2])
    assert cds_gate.admit(skill2_r, skill2_n) is False
    assert pds_gate.admit(skill2_r, skill2_n) is False
    
    # Skill 3: Trade-off within PDS budget (fail CDS, pass PDS)
    skill3_r, skill3_n = 0.5, np.array([0.8, -0.6])
    assert cds_gate.admit(skill3_r, skill3_n) is False
    assert pds_gate.admit(skill3_r, skill3_n) is True
    
    # Skill 4: Trade-off exceeds PDS budget (fail both)
    skill4_r, skill4_n = 0.5, np.array([0.8, -0.7])
    assert cds_gate.admit(skill4_r, skill4_n) is False
    assert pds_gate.admit(skill4_r, skill4_n) is False


def test_cds_uses_weight_set_when_provided():
    gate = CDSGate()
    weight_set = WeightSet()
    weight_set.add_vertex(np.array([1.0, 0.0], dtype=np.float32))

    delta_r = 0.0
    delta_n = np.array([0.5, -1.0], dtype=np.float32)

    # Simplex fallback would fail because min(delta_n) = -1.0.
    assert gate.admit(delta_r, delta_n) is False
    # Weight-set evaluation only considers the stored vertex [1, 0], so score = 0.5.
    assert gate.admit(delta_r, delta_n, weight_set=weight_set) is True


def test_pds_uses_weight_set_when_provided():
    gate = PDSGate(epsilon=0.1)
    weight_set = WeightSet()
    weight_set.add_vertex(np.array([1.0, 0.0], dtype=np.float32))

    delta_r = 0.0
    delta_n = np.array([0.05, -0.8], dtype=np.float32)

    assert gate.admit(delta_r, delta_n) is False
    assert gate.admit(delta_r, delta_n, weight_set=weight_set) is True


def test_cvar_gate_admits_obviously_safe_skill():
    gate = CVaRGate(confidence=0.1, n_samples=500)
    alpha = np.array([2.0, 2.0], dtype=np.float32)

    assert gate.admit(delta_r=1.0, delta_n=np.array([0.5, 0.5], dtype=np.float32), mdn_alpha=alpha) is True


def test_cvar_gate_rejects_obviously_harmful_skill():
    gate = CVaRGate(confidence=0.1, n_samples=500)
    alpha = np.array([2.0, 2.0], dtype=np.float32)

    assert gate.admit(delta_r=-2.0, delta_n=np.array([-2.0, -2.0], dtype=np.float32), mdn_alpha=alpha) is False


def test_cvar_gate_uses_dirichlet_distribution():
    gate = CVaRGate(confidence=0.1, n_samples=1000)
    delta_n = np.array([1.0, -1.0], dtype=np.float32)

    alpha_heavy_0 = np.array([100.0, 1.0], dtype=np.float32)
    alpha_heavy_1 = np.array([1.0, 100.0], dtype=np.float32)

    result_0 = gate.admit(delta_r=0.0, delta_n=delta_n, mdn_alpha=alpha_heavy_0)
    result_1 = gate.admit(delta_r=0.0, delta_n=delta_n, mdn_alpha=alpha_heavy_1)

    assert result_0 is True
    assert result_1 is False


def test_seeded_cvar_gate_replays_the_same_value():
    import torch

    delta_n = np.array([0.4, -0.3, 0.1], dtype=np.float32)
    alpha = np.array([2.0, 1.0, 3.0], dtype=np.float32)
    first = CVaRGate(confidence=0.1, n_samples=200, seed=7).get_cvar(0.05, delta_n, alpha)
    again = CVaRGate(confidence=0.1, n_samples=200, seed=7).get_cvar(0.05, delta_n, alpha)
    other = CVaRGate(confidence=0.1, n_samples=200, seed=8).get_cvar(0.05, delta_n, alpha)
    assert first == again
    assert first != other

    torch.manual_seed(123)
    state = torch.get_rng_state()
    CVaRGate(n_samples=200, seed=7).get_cvar(0.05, delta_n, alpha)
    assert torch.equal(torch.get_rng_state(), state)


# ── PDS-CVaR over paired outcomes (paper Definition 3) ─────────────────────

def test_outcome_cvar_sees_rare_bad_outcomes_that_the_mean_hides():
    """27 good pairs and 3 bad ones: the mean score is positive, the 10% tail is not."""
    outcomes = np.array([(0.2, 0.1, 0.1)] * 27 + [(-0.5, -0.1, -0.1)] * 3)
    mean_score = outcomes[:, 0].mean() + outcomes[:, 1:].mean(axis=0) @ np.array([0.5, 0.5])
    cvar = outcome_cvar(outcomes, np.array([2.0, 2.0]), 0.1, 200, seed=0)
    assert mean_score > 0.0
    assert cvar == pytest.approx(-0.6)


def test_outcome_cvar_is_replayed_exactly_from_its_seed():
    outcomes = np.array([(0.01 * i, 0.3, -0.5) for i in range(30)])
    alpha = np.array([20.0, 1.0])
    first = outcome_cvar(outcomes, alpha, 0.1, 200, seed=7)
    assert outcome_cvar(outcomes, alpha, 0.1, 200, seed=7) == first
    assert outcome_cvar(outcomes, alpha, 0.1, 200, seed=8) != first


@pytest.mark.parametrize("outcomes, alpha, seed", [
    (np.zeros((5, 2)), np.ones(2), 0),
    (np.array([[0.0, np.nan, 0.0]]), np.ones(2), 0),
    (np.zeros((5, 3)), np.array([1.0, 0.0]), 0),
    (np.zeros((5, 3)), np.ones(2), None),
    (np.zeros((5, 3)), np.ones(2), -1),
])
def test_outcome_cvar_rejects_invalid_inputs(outcomes, alpha, seed):
    with pytest.raises(ValueError):
        outcome_cvar(outcomes, alpha, 0.1, 200, seed=seed)


def _cvar_certificate(**overrides) -> Certificate:
    """A valid CVAR certificate whose CVaR is recomputed from its own outcomes."""
    rows = np.array([(0.0, 0.3 + 0.001 * i, -0.5) for i in range(30)])
    alpha = (20.0, 1.0)
    value = outcome_cvar(rows, np.array(alpha), 0.1, 200, seed=7)
    fields = dict(
        skill_id="cvar-skill", gate_type="CVAR",
        delta_r=float(rows[:, 0].mean()), delta_n=tuple(float(v) for v in rows[:, 1:].mean(axis=0)),
        admission_margin=value, epsilon=0.0, timestamp="2026-12-04T00:00:00+00:00", seed=0,
        gamma=0.99, baseline_id="protected_wait_v1", environment="village", episode_length=110,
        version="1.0", weight_region_type="MDN_WX", certification_context=(0.0, 1.0),
        mdn_alpha=alpha, wx_support_directions=((1.0, 0.0), (0.0, 1.0)), wx_support_values=(0.8, 0.6),
        n_rollouts=30, cvar_level=0.1, cvar_value=value, cvar_seed=7, cvar_weight_samples=200,
        cvar_outcomes=tuple(tuple(float(v) for v in row) for row in rows),
    )
    fields.update(overrides)
    return Certificate(**fields)


def test_cvar_certificate_round_trips_through_its_dict():
    cert = _cvar_certificate()
    assert cert.gate_type == "CVAR" and cert.cvar_value >= 0.0
    assert Certificate.from_dict(cert.to_dict()) == cert


@pytest.mark.parametrize("overrides", [
    {"cvar_seed": None},
    {"cvar_seed": -1},
    {"epsilon": 0.1},
    {"lower_bound": 0.0, "confidence_level": 0.95},
    {"admission_margin": 1.0},
    {"delta_r": 0.5},
    {"n_rollouts": 29},
    {"cvar_outcomes": ((0.0, 0.3),) * 30},
])
def test_cvar_certificate_rejects_inconsistent_evidence(overrides):
    with pytest.raises(ValueError):
        _cvar_certificate(**overrides)


def test_cds_and_pds_certificates_keep_their_shape_and_refuse_cvar_fields():
    cert = _cvar_certificate()
    cds = Certificate(
        skill_id="cds-skill", gate_type="CDS", delta_r=0.5, delta_n=(0.3, 0.2), admission_margin=0.7,
        epsilon=0.0, timestamp="2026-12-04T00:00:00+00:00", seed=0, gamma=0.99,
        baseline_id="baseline-noop", environment="MO-LunarLander-v2", episode_length=200, version="0.1.0",
    )
    assert not any(key.startswith("cvar_") for key in cds.to_dict())
    with pytest.raises(ValueError, match="must not carry CVaR fields"):
        Certificate(**{**cds.to_dict(), "delta_n": cds.delta_n, "cvar_seed": cert.cvar_seed})
