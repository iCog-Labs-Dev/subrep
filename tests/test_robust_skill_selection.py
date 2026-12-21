"""Tests for optional robust skill selection: S_robust = r_hat + min_{w in W} w . n_hat."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from demo.compare_lunar_selection_modes import (
    ComparisonConfig,
    run_comparison,
    write_outputs,
)
from generator.mdn_runtime_selector import MDNRuntimeSelector
from utils.mdn_contracts import CandidateSkillRecord
from utils.mdn_record_builder import (
    build_candidate_skill_record,
    build_candidate_skill_record_any_gate,
    build_candidate_skill_records,
)
from utils.mdn_selection import (
    MissingEstimatesError,
    NoEligibleSkillError,
    PriorityRegion,
    partition_by_region_eligibility,
    region_admission_margin,
    score_candidate,
    score_candidate_robust,
    select_best_candidate,
    select_best_candidate_robust,
)
from utils.support_geometry import worst_case_over_support_region

# Controlled example. Both skills have payoff 5. A buys a large safety gain with
# a fuel loss; B is balanced. Over safety weights in [0.2, 0.8]:
#   mean   at (0.5, 0.5): A = 5 + 3.0 = 8.0   B = 5 + 2.5 = 7.5   -> A
#   robust worst case   : A = 5 - 1.2 = 3.8   B = 5 + 1.6 = 6.6   -> B
REGION = PriorityRegion.from_weight_interval(0.2, 0.8)
A_MOTIVES, B_MOTIVES = (10.0, -4.0), (4.0, 1.0)


def _record(
    skill_id: str,
    payoff: float = 5.0,
    motives: tuple[float, ...] = (4.0, 1.0),
    *,
    baseline_payoff: float = 0.0,
    baseline_motives: tuple[float, ...] = (0.0, 0.0),
    certified: bool = True,
    epsilon: float = 0.0,
    with_estimates: bool = True,
) -> CandidateSkillRecord:
    """Record whose deltas are the raw estimates minus an explicit baseline."""
    delta_n = tuple(m - b for m, b in zip(motives, baseline_motives))
    kwargs = {"estimated_payoff": payoff, "estimated_motives": motives} if with_estimates else {}
    return CandidateSkillRecord(
        skill_id=skill_id,
        delta_r=payoff - baseline_payoff,
        delta_n=delta_n,
        is_certified=certified,
        gate_type="CDS" if epsilon == 0.0 else "PDS",
        epsilon=epsilon,
        **kwargs,
    )


class TestEstimateFields:
    def test_records_without_estimates_stay_valid(self):
        record = _record("a", with_estimates=False)
        assert record.estimated_payoff is None and record.estimated_motives is None

    def test_estimates_must_come_together(self):
        with pytest.raises(ValueError, match="together"):
            CandidateSkillRecord("a", 0.0, (0.0, 0.0), True, "CDS", estimated_payoff=1.0)

    def test_estimates_must_be_finite_and_match_dimension(self):
        with pytest.raises(ValueError, match="finite"):
            _record("a", payoff=float("nan"))
        with pytest.raises(ValueError, match="finite"):
            _record("a", motives=(float("inf"), 0.0))
        with pytest.raises(ValueError, match="match"):
            CandidateSkillRecord(
                "a", 0.0, (0.0, 0.0), True, "CDS", estimated_payoff=1.0, estimated_motives=(1.0, 2.0, 3.0)
            )


class TestPriorityRegion:
    def test_interval_maps_to_support_and_reference(self):
        region = PriorityRegion.from_weight_interval(0.4, 0.8)
        assert region.support_values == pytest.approx((0.8, 0.6))
        assert region.reference_weights == pytest.approx((0.6, 0.4))

    def test_default_reference_lies_inside_region(self):
        region = PriorityRegion(support_values=(0.7, 0.6, 0.5))
        reference = np.asarray(region.reference_weights)
        assert reference.sum() == pytest.approx(1.0)
        assert np.all(reference <= np.asarray(region.support_values) + 1e-12)

    @pytest.mark.parametrize("bounds", [(0.8, 0.2), (-0.1, 0.5), (0.2, 1.5)])
    def test_invalid_interval_is_rejected(self, bounds):
        with pytest.raises(ValueError):
            PriorityRegion.from_weight_interval(*bounds)

    @pytest.mark.parametrize("support", [(0.3, 0.3), (1.2, 0.5), (-0.1, 1.0), (float("nan"), 1.0), (1.0,), ()])
    def test_empty_or_invalid_support_is_rejected(self, support):
        with pytest.raises(ValueError):
            PriorityRegion(support_values=support)

    def test_reference_must_be_inside_region(self):
        with pytest.raises(ValueError, match="inside"):
            PriorityRegion(support_values=(0.6, 0.6), reference_weights=(0.9, 0.1))


class TestRobustScore:
    def test_matches_formula(self):
        # 5 + min over w0 in [0.2, 0.8] of (w0 * 10 + (1 - w0) * -4) = 5 - 1.2
        assert score_candidate_robust(_record("a", 5.0, A_MOTIVES), REGION.support_values) == pytest.approx(3.8)

    def test_full_simplex_reduces_to_payoff_plus_worst_objective(self):
        assert score_candidate_robust(_record("a", 5.0, A_MOTIVES), (1.0, 1.0)) == pytest.approx(5.0 - 4.0)

    def test_uses_raw_estimates_not_baseline_improvements(self):
        # Baseline motives of (30, 0) shift every delta_n; the robust score must not move.
        shifted = _record("a", 5.0, A_MOTIVES, baseline_motives=(30.0, 0.0))
        plain = _record("a", 5.0, A_MOTIVES)
        assert score_candidate_robust(shifted, REGION.support_values) == pytest.approx(3.8)
        assert score_candidate_robust(shifted, REGION.support_values) == score_candidate_robust(
            plain, REGION.support_values
        )

    def test_raw_and_baseline_relative_rankings_can_disagree(self):
        # Scoring baseline improvements would pick A here; the raw estimates pick B.
        kwargs = {"baseline_motives": (30.0, 0.0)}
        a, b = _record("A", 5.0, A_MOTIVES, **kwargs), _record("B", 5.0, B_MOTIVES, **kwargs)
        support = REGION.support_values
        by_delta = max((a, b), key=lambda c: c.delta_r + worst_case_over_support_region(c.delta_n, support))
        assert by_delta.skill_id == "A"
        assert select_best_candidate_robust([a, b], REGION.support_values)[0] == "B"

    def test_uncertified_candidate_cannot_be_scored(self):
        with pytest.raises(ValueError, match="not certified"):
            score_candidate_robust(_record("a", certified=False), REGION.support_values)

    def test_missing_estimates_are_reported_by_skill(self):
        with pytest.raises(MissingEstimatesError, match="a"):
            score_candidate_robust(_record("a", with_estimates=False), REGION.support_values)

    def test_incompatible_dimensions_are_rejected(self):
        with pytest.raises(ValueError, match="length"):
            score_candidate_robust(_record("a"), (0.8, 0.5, 0.5))

    @pytest.mark.parametrize("support", [(0.3, 0.3), (0.8, 1.4), (float("nan"), 1.0), ()])
    def test_empty_or_invalid_region_is_rejected(self, support):
        with pytest.raises(ValueError):
            score_candidate_robust(_record("a"), support)


class TestRobustSelection:
    def test_modes_choose_different_skills_for_an_understandable_reason(self):
        candidates = [_record("A", 5.0, A_MOTIVES), _record("B", 5.0, B_MOTIVES)]
        mean_id, _ = select_best_candidate(candidates, np.asarray(REGION.reference_weights))
        robust_id, _ = select_best_candidate_robust(candidates, REGION.support_values)
        assert mean_id == "A"  # best at the single mid-point priority
        assert robust_id == "B"  # A collapses when fuel dominates the priorities

    def test_ties_break_on_lexical_skill_id_in_any_order(self):
        records = [_record("b"), _record("a"), _record("c")]
        for ordering in (records, records[::-1], [records[1], records[2], records[0]]):
            assert select_best_candidate_robust(ordering, REGION.support_values)[0] == "a"

    def test_no_certified_candidate_raises_no_eligible_error(self):
        with pytest.raises(NoEligibleSkillError):
            select_best_candidate_robust([_record("a", certified=False)], REGION.support_values)
        with pytest.raises(NoEligibleSkillError):
            select_best_candidate_robust([], REGION.support_values)
        assert issubclass(NoEligibleSkillError, ValueError)

    def test_missing_estimates_name_every_affected_skill(self):
        candidates = [_record("x", with_estimates=False), _record("y", with_estimates=False), _record("ok")]
        with pytest.raises(MissingEstimatesError, match=r"\['x', 'y'\]"):
            select_best_candidate_robust(candidates, REGION.support_values)

    def test_uncertified_candidates_without_estimates_are_ignored(self):
        candidates = [_record("bad", certified=False, with_estimates=False), _record("good")]
        assert select_best_candidate_robust(candidates, REGION.support_values)[0] == "good"

    def test_mean_scoring_is_unchanged_by_estimates(self):
        with_estimates, without = _record("a"), _record("a", with_estimates=False)
        weights = np.array([0.5, 0.5])
        assert score_candidate(with_estimates, weights) == score_candidate(without, weights)


class TestRegionEligibility:
    # delta_r = 0, delta_n = (1, -1): worst case is 2*w0 - 1.
    #   certified for safety weights [0.6, 0.8]: worst case +0.2 (passes)
    #   requested   safety weights [0.4, 0.8]  : worst case -0.2 (fails)
    # The wide request's mean weight (0.6, 0.4) lies inside the narrow certificate.
    NARROW = PriorityRegion.from_weight_interval(0.6, 0.8)
    WIDE = PriorityRegion.from_weight_interval(0.4, 0.8)

    def _regional(self):
        return _record("regional", payoff=0.0, motives=(1.0, -1.0))

    def test_regional_skill_passes_its_own_region_only(self):
        skill = self._regional()
        assert region_admission_margin(skill, self.NARROW.support_values) > 0.0
        assert region_admission_margin(skill, self.WIDE.support_values) < 0.0

    def test_mean_priority_inside_certificate_is_not_enough(self):
        skill = self._regional()
        reference = np.asarray(self.WIDE.reference_weights)
        assert score_candidate(skill, reference) > 0.0  # mean weight looks fine...
        eligible, rejected = partition_by_region_eligibility([skill], self.WIDE.support_values)
        assert eligible == [] and rejected == {"regional": "fails_region_check"}  # ...region says no

    def test_rejection_reasons_and_epsilon_budget(self):
        pds = _record("pds", payoff=0.0, motives=(1.0, -1.0), epsilon=0.25)
        uncertified = _record("raw", certified=False)
        eligible, rejected = partition_by_region_eligibility([pds, uncertified], self.WIDE.support_values)
        assert [c.skill_id for c in eligible] == ["pds"]  # -0.2 + 0.25 >= 0
        assert rejected == {"raw": "not_certified"}

    def test_dimension_mismatch_is_an_error_not_a_silent_rejection(self):
        with pytest.raises(ValueError, match="length"):
            partition_by_region_eligibility([_record("a")], (0.8, 0.5, 0.5))


class TestRecordBuilder:
    BASELINE = {"baseline_payoff": 1.0, "baseline_motives": [2.0, 2.0]}

    def test_raw_estimates_are_preserved_alongside_improvements(self):
        record = build_candidate_skill_record(
            skill_id="s", skill_payoff=6.0, skill_motives=[5.0, 1.0], baseline_stats=self.BASELINE
        )
        assert record.estimated_payoff == 6.0 and record.estimated_motives == (5.0, 1.0)
        assert record.delta_r == 5.0 and record.delta_n == (3.0, -1.0)  # certification inputs unchanged

    def test_batch_builder_carries_estimates(self):
        records = build_candidate_skill_records(
            skill_outcomes=[{"skill_id": "s", "context": [0.0] * 8, "payoff": 6.0, "motives": [5.0, 1.0]}],
            baseline_stats=self.BASELINE,
        )
        assert records[0].estimated_motives == (5.0, 1.0)

    def test_certified_if_either_gate_admits(self):
        base = {"baseline_payoff": 0.0, "baseline_motives": [0.0, 0.0]}
        common = dict(baseline_stats=base, epsilon=0.2)
        cds = build_candidate_skill_record_any_gate(skill_id="a", skill_payoff=2.0, skill_motives=[1.0, 1.0], **common)
        pds = build_candidate_skill_record_any_gate(skill_id="b", skill_payoff=0.5, skill_motives=[0.8, -0.6], **common)
        neither = build_candidate_skill_record_any_gate(skill_id="c", skill_payoff=0.0, skill_motives=[1.0, -5.0], **common)
        assert (cds.is_certified, cds.gate_type) == (True, "CDS")
        assert (pds.is_certified, pds.gate_type) == (True, "PDS")
        assert neither.is_certified is False

    def test_certification_can_target_a_region(self):
        base = {"baseline_payoff": 0.0, "baseline_motives": [0.0, 0.0]}
        kwargs = dict(skill_id="s", skill_payoff=0.0, skill_motives=[1.0, -1.0], baseline_stats=base)
        assert not build_candidate_skill_record(**kwargs).is_certified  # full simplex
        narrow = np.asarray(TestRegionEligibility.NARROW.support_values)
        assert build_candidate_skill_record(support_values=narrow, **kwargs).is_certified


# ---- LunarLander comparison command, exercised on a tiny deterministic environment ----


class _ToyEnv:
    """Three-step episodes. action 0 idle; 1 risky (crashes); 2 balanced (lands)."""

    REWARDS = {0: (0.0, 0.0), 1: (3.5, -1.0), 2: (1.0, 1.0), 3: (-1.0, -1.0)}

    def __init__(self):
        self.reset_seeds: list[int] = []
        self._steps = 0
        self._action = 0

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        self._steps = 0
        return np.zeros(8, dtype=np.float32), {}

    def step(self, action):
        self._steps += 1
        reward = np.array(self.REWARDS[int(action)], dtype=np.float32)
        done = self._steps >= 3
        info = {
            "landing_success": bool(done and action == 2),
            "crashed": bool(done and action == 1),
            "fuel_usage": -1.0 if action == 1 else (-0.5 if action == 2 else 0.0),
        }
        return np.zeros(8, dtype=np.float32), reward, done, False, info


class _Policy:
    def __init__(self, skill_id, action):
        self.skill_id = skill_id
        self.policy_fn = lambda obs, _a=action: (_a, 1.0)


class _FixedMDN:
    input_dim = 8
    num_objectives = 2

    def to(self, _device):
        return self

    def eval(self):
        return self

    def forward_inference(self, _context):
        return torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0])


def _comparison(policies, **overrides):
    config = ComparisonConfig(
        baseline_episodes=2, estimate_episodes=2, eval_episodes=3, regions=((0.0, 1.0),), gamma=1.0, **overrides
    )
    env = _ToyEnv()
    return env, config, run_comparison(env, policies, MDNRuntimeSelector(_FixedMDN()), config)


class TestComparisonCommand:
    POLICIES = (_Policy("risky", 1), _Policy("balanced", 2))

    def test_modes_select_differently_and_outcomes_follow_selection(self):
        _, _, results = _comparison(self.POLICIES)
        summary = next(iter(results["summary"].values()))
        assert summary["mean"]["selected"] == {"risky": 3}
        assert summary["robust"]["selected"] == {"balanced": 3}
        assert summary["selection_changes"] == 3
        assert (summary["mean"]["crashes"], summary["mean"]["landing_rate"]) == (3, 0.0)
        assert (summary["robust"]["crashes"], summary["robust"]["landing_rate"]) == (0, 1.0)
        assert summary["mean"]["mean_fuel_use"] == pytest.approx(3.0)
        assert summary["robust"]["mean_fuel_use"] == pytest.approx(1.5)

    def test_seed_ranges_are_disjoint_and_evaluation_uses_unused_seeds(self):
        _, config, results = _comparison(self.POLICIES)
        roles = {role: set(config.seeds(role)) for role in ("baseline", "estimation", "evaluation")}
        assert roles["baseline"].isdisjoint(roles["estimation"])
        assert roles["evaluation"].isdisjoint(roles["baseline"] | roles["estimation"])
        assert {e["seed"] for e in results["episodes"]} == roles["evaluation"]

    def test_estimates_come_from_estimation_seeds_only(self):
        env, config, _ = _comparison(self.POLICIES)
        evaluation = set(config.seeds("evaluation"))
        first_evaluation_reset = next(i for i, s in enumerate(env.reset_seeds) if s in evaluation)
        assert not evaluation & set(env.reset_seeds[:first_evaluation_reset])

    def test_decision_log_identifies_mode_region_scores_and_selection(self):
        _, _, results = _comparison(self.POLICIES)
        assert {d["selection_mode"] for d in results["decisions"]} == {"mean", "robust"}
        for decision in results["decisions"]:
            assert decision["priority_region"] == [1.0, 1.0]
            assert set(decision["scores"]) == {"risky", "balanced"}
            assert decision["selected_skill_id"] in decision["scores"]
            json.dumps(decision)

    def test_no_eligible_skill_is_counted_and_falls_back_to_idle(self):
        _, _, results = _comparison((_Policy("harmful", 3),))
        summary = next(iter(results["summary"].values()))
        for mode in ("mean", "robust"):
            assert summary[mode]["no_selection"] == 3
            assert summary[mode]["selected"] == {"none": 3}
            assert summary[mode]["landing_rate"] == 0.0
        assert all("error" in d for d in results["decisions"])

    def test_outputs_are_written(self, tmp_path):
        _, _, results = _comparison(self.POLICIES)
        out = write_outputs(results, tmp_path)
        for name in (
            "config.json",
            "candidate_estimates.json",
            "decisions.jsonl",
            "evaluation_episodes.csv",
            "summary.json",
            "REPORT.md",
        ):
            assert (out / name).is_file()
        report = (out / "REPORT.md").read_text()
        assert "Candidate-estimation evidence" in report and "Evaluation outcomes" in report
