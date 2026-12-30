from __future__ import annotations

import numpy as np
import pytest
import torch

from utils.mdn_contracts import CandidateSkillRecord
from utils.mdn_selection import (
    alpha_to_mean_weights,
    robust_raw_score,
    sample_dirichlet_weights,
    score_candidate,
    select_best_candidate,
)


def test_alpha_to_mean_weights_sums_to_one():
    alpha = np.array([2.0, 3.0], dtype=np.float32)
    weights = alpha_to_mean_weights(alpha)

    assert weights.shape == (2,)
    assert np.allclose(weights.sum(), 1.0)


def test_sample_dirichlet_weights_returns_simplex_sample_and_finite_log_prob():
    torch.manual_seed(0)
    alpha = torch.tensor([2.0, 3.0], dtype=torch.float32)

    weights, log_prob = sample_dirichlet_weights(alpha)

    assert weights.shape == (2,)
    assert torch.all(weights >= 0)
    assert torch.allclose(weights.sum(), torch.tensor(1.0))
    assert torch.isfinite(log_prob)


def test_sample_dirichlet_weights_supports_batched_alpha():
    torch.manual_seed(0)
    alpha = torch.tensor([[2.0, 3.0], [1.5, 4.5]], dtype=torch.float32)

    weights, log_prob = sample_dirichlet_weights(alpha)

    assert weights.shape == (2, 2)
    assert log_prob.shape == (2,)
    assert torch.allclose(weights.sum(dim=1), torch.ones(2))


def test_score_candidate_matches_manual_calculation():
    candidate = CandidateSkillRecord(
        skill_id="skill_a",
        delta_r=0.4,
        delta_n=(0.2, -0.1),
        is_certified=True,
        gate_type="CDS",
    )
    weights = np.array([0.25, 0.75], dtype=np.float32)

    score = score_candidate(candidate, weights)
    expected = 0.4 + 0.25 * 0.2 + 0.75 * (-0.1)

    assert np.isclose(score, expected)


def test_score_candidate_rejects_uncertified_candidate():
    candidate = CandidateSkillRecord(
        skill_id="skill_a",
        delta_r=0.4,
        delta_n=(0.2, -0.1),
        is_certified=False,
        gate_type="CDS",
    )

    with pytest.raises(ValueError, match="not certified"):
        score_candidate(candidate, np.array([0.5, 0.5], dtype=np.float32))


def test_select_best_candidate_ignores_uncertified_candidates():
    candidates = (
        CandidateSkillRecord(
            skill_id="bad_but_high",
            delta_r=10.0,
            delta_n=(10.0, 10.0),
            is_certified=False,
            gate_type="CDS",
        ),
        CandidateSkillRecord(
            skill_id="good_a",
            delta_r=0.4,
            delta_n=(0.2, 0.0),
            is_certified=True,
            gate_type="CDS",
        ),
        CandidateSkillRecord(
            skill_id="good_b",
            delta_r=0.3,
            delta_n=(0.5, 0.1),
            is_certified=True,
            gate_type="PDS",
        ),
    )
    weights = np.array([0.5, 0.5], dtype=np.float32)

    selected_skill_id, selected_score = select_best_candidate(candidates, weights)

    assert selected_skill_id in {"good_a", "good_b"}
    assert np.isfinite(selected_score)


def test_select_best_candidate_raises_when_no_certified_candidates_exist():
    candidates = (
        CandidateSkillRecord(
            skill_id="skill_a",
            delta_r=0.4,
            delta_n=(0.2, -0.1),
            is_certified=False,
            gate_type="CDS",
        ),
    )
    with pytest.raises(ValueError, match="No certified candidates"):
        select_best_candidate(candidates, np.array([0.5, 0.5], dtype=np.float32))


def test_robust_raw_score_full_simplex():
    # 0.25 + min(0.4, -0.1, 0.9) = 0.25 - 0.1 = 0.15
    assert robust_raw_score(0.25, [0.4, -0.1, 0.9]) == pytest.approx(0.15)


def test_robust_raw_score_capped_region():
    # 0.25*0.2 + (1.0 - 0.25)*0.9 = 0.05 + 0.675 = 0.725
    assert robust_raw_score(0.0, [0.2, 0.9], [0.25, 1.0]) == pytest.approx(0.725)


def test_robust_raw_score_uses_raw_outcomes_not_improvements():
    option_a_n = [0.0, -1.0]
    option_b_n = [-0.5, -0.5]
    # A: 0 + min(0, -1) = -1.0; B: 0 + min(-0.5, -0.5) = -0.5
    assert robust_raw_score(0.0, option_a_n) == pytest.approx(-1.0)
    assert robust_raw_score(0.0, option_b_n) == pytest.approx(-0.5)
    # The ruled-out improvement form would score A and B from minus baseline:
    # A delta_n = [0, 0] -> 0, while B delta_n = [-0.5, 0.5] -> -0.5;
    # that would rank A above B and is not implemented.


def test_paper_section_5_robust_raw_counterexample():
    w0 = [0.35, 0.15, 0.20, 0.20, 0.05, 0.05]
    o5_delta_n = [0.40, 0.05, -0.08, 0.0, -0.03, 0.02]
    o11_delta_n = [0.30, 0.0, -0.05, 0.0, -0.02, 0.15]
    # The paper gives deltas only, so the baseline raw vector below is assumed
    # explicitly before deriving both options' raw motive vectors.
    baseline_n = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    o5_raw_n = list(np.asarray(baseline_n) + np.asarray(o5_delta_n))
    o11_raw_n = list(np.asarray(baseline_n) + np.asarray(o11_delta_n))

    # 0.35*0.40 + 0.15*0.05 + 0.20*(-0.08) + 0.20*0
    # + 0.05*(-0.03) + 0.05*0.02
    # = 0.140 + 0.0075 - 0.016 + 0 - 0.0015 + 0.001 = 0.131
    assert score_candidate(
        CandidateSkillRecord(
            skill_id="O5", delta_r=0.0, delta_n=tuple(o5_delta_n), is_certified=True, gate_type="PDS"
        ),
        np.asarray(w0),
    ) == pytest.approx(0.131)
    # 0.35*0.30 + 0.15*0 + 0.20*(-0.05) + 0.20*0
    # + 0.05*(-0.02) + 0.05*0.15
    # = 0.105 - 0.010 - 0.001 + 0.0075 = 0.1015
    assert score_candidate(
        CandidateSkillRecord(
            skill_id="O11", delta_r=0.0, delta_n=tuple(o11_delta_n), is_certified=True, gate_type="PDS"
        ),
        np.asarray(w0),
    ) == pytest.approx(0.1015)

    # Both options and the baseline have raw payoff 0.
    assert robust_raw_score(0.0, o5_raw_n) == pytest.approx(0.42)
    assert robust_raw_score(0.0, o11_raw_n) == pytest.approx(0.45)


@pytest.mark.parametrize(
    ("raw_r", "raw_n", "support_values"),
    [
        (float("nan"), [0.0, 1.0], None),
        (0.0, [0.0, float("inf")], None),
        (0.0, [], None),
        (0.0, [[0.0, 1.0]], None),
        (0.0, [0.0, 1.0], [0.5]),
        (0.0, [0.0, 1.0], [0.2, 0.2]),
    ],
)
def test_robust_raw_score_validates_inputs(raw_r, raw_n, support_values):
    with pytest.raises(ValueError):
        robust_raw_score(raw_r, raw_n, support_values)
