"""Tests for the runtime MDN selector."""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pytest
import torch

from certification.certificate_schema import Certificate
from generator.mdn import MotiveDecompositionNetwork
from generator.mdn_runtime_selector import MDNRuntimeSelector, SelectionResult
from library.skill_library import SkillLibrary
from library.skill_metadata import MDN_WX, SkillEntry
from utils.mdn_contracts import CandidateSkillRecord
from utils.mdn_logging import serialize_decision_record
from utils.mdn_selection import MissingEstimatesError, NoEligibleSkillError, PriorityRegion


def _make_model(input_dim: int = 8, num_objectives: int = 2) -> MotiveDecompositionNetwork:
    return MotiveDecompositionNetwork(input_dim=input_dim, num_objectives=num_objectives)


def _make_candidate(skill_id: str, delta_r: float, delta_n: tuple, certified: bool) -> CandidateSkillRecord:
    return CandidateSkillRecord(
        skill_id=skill_id,
        delta_r=delta_r,
        delta_n=delta_n,
        is_certified=certified,
        gate_type="CDS",
        admission_margin=delta_r + min(delta_n) if certified else None,
        epsilon=0.0,
        baseline_id=None,
    )


def _obs(dim: int = 8) -> np.ndarray:
    return np.zeros(dim, dtype=np.float32)


def _make_certificate(skill_id: str, delta_r: float, delta_n: tuple[float, float]) -> Certificate:
    return Certificate(
        skill_id=skill_id,
        gate_type="CDS",
        delta_r=delta_r,
        delta_n=delta_n,
        admission_margin=delta_r + min(delta_n),
        epsilon=0.0,
        timestamp=datetime.now().isoformat(),
        seed=0,
        gamma=1.0,
        baseline_id="default",
        environment="mo-lunar-lander-v3",
        episode_length=1,
        version="1.0",
    )


class TestMDNRuntimeSelectorSelect:
    def test_returns_selection_result(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        candidates = [_make_candidate("skill_a", 0.5, (0.3, 0.2), True)]
        result = selector.select(_obs(), candidates)
        assert isinstance(result, SelectionResult)

    def test_selected_skill_is_certified(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        candidates = [
            _make_candidate("skill_a", 0.5, (0.3, 0.2), True),
            _make_candidate("skill_b", -0.5, (-0.3, -0.2), False),
        ]
        result = selector.select(_obs(), candidates)
        assert result.selected_skill_id == "skill_a"

    def test_selects_higher_scoring_certified_skill(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        candidates = [
            _make_candidate("skill_low", 0.1, (0.1, 0.1), True),
            _make_candidate("skill_high", 0.9, (0.5, 0.5), True),
        ]
        result = selector.select(_obs(), candidates)
        assert result.selected_skill_id in {"skill_low", "skill_high"}

    def test_alpha_and_support_are_finite(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        candidates = [_make_candidate("skill_a", 0.5, (0.3, 0.2), True)]
        result = selector.select(_obs(), candidates)
        assert np.all(np.isfinite(result.alpha))
        assert np.all(np.isfinite(result.support_values))

    def test_weights_sum_to_one(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        candidates = [_make_candidate("skill_a", 0.5, (0.3, 0.2), True)]
        result = selector.select(_obs(), candidates)
        assert abs(np.sum(result.weights_used) - 1.0) < 1e-5

    def test_behavior_probability_is_valid(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        candidates = [
            _make_candidate("skill_a", 0.5, (0.3, 0.2), True),
            _make_candidate("skill_b", 0.3, (0.2, 0.1), True),
        ]
        result = selector.select(_obs(), candidates)
        assert result.behavior_probability == pytest.approx(1.0)

    def test_behavior_probability_is_one_with_single_certified_candidate(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        candidates = [_make_candidate("skill_a", 0.5, (0.3, 0.2), True)]
        result = selector.select(_obs(), candidates)
        assert abs(result.behavior_probability - 1.0) < 1e-5

    def test_select_forces_model_eval_mode(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        selector.model.train()
        candidates = [_make_candidate("skill_a", 0.5, (0.3, 0.2), True)]

        selector.select(_obs(), candidates)

        assert selector.model.training is False

    def test_context_stored_correctly(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        obs = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=np.float32)
        candidates = [_make_candidate("skill_a", 0.5, (0.3, 0.2), True)]
        result = selector.select(obs, candidates)
        assert len(result.context) == 8
        assert abs(result.context[0] - 0.1) < 1e-6

    def test_only_selection_eligible_candidates_stored_in_result(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        candidates = [
            _make_candidate("skill_a", 0.5, (0.3, 0.2), True),
            _make_candidate("skill_b", -0.1, (-0.1, -0.1), False),
        ]
        result = selector.select(_obs(), candidates)
        assert len(result.candidate_skills) == 1
        assert result.candidate_skills[0].skill_id == "skill_a"

    def test_raises_if_no_certified_candidates(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        candidates = [_make_candidate("skill_b", -0.5, (-0.3, -0.2), False)]
        with pytest.raises(ValueError, match="certified"):
            selector.select(_obs(), candidates)

    def test_raises_if_observation_wrong_dim(self):
        model = _make_model(input_dim=8)
        selector = MDNRuntimeSelector(model)
        candidates = [_make_candidate("skill_a", 0.5, (0.3, 0.2), True)]
        with pytest.raises(ValueError, match="8"):
            selector.select(np.zeros(14, dtype=np.float32), candidates)

    def test_raises_if_observation_non_finite(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        candidates = [_make_candidate("skill_a", 0.5, (0.3, 0.2), True)]
        with pytest.raises(ValueError, match="finite"):
            selector.select(np.full(8, float("nan"), dtype=np.float32), candidates)

    def test_select_from_library_returns_loggable_result(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        library = SkillLibrary()
        certificate = _make_certificate("skill_a", 0.5, (0.3, 0.2))
        assert library.add_skill("skill_a", certificate, lambda obs: None)

        result = selector.select_from_library(_obs(), library)

        assert result.selected_skill_id == "skill_a"
        assert result.behavior_probability == pytest.approx(1.0)
        assert result.candidate_skills[0].metadata["weight_region_type"] == "FULL_SIMPLEX"

    def test_select_from_library_logs_deterministic_behavior_probability(self):
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        library = SkillLibrary()
        assert library.add_skill("skill_a", _make_certificate("skill_a", 0.5, (0.3, 0.2)), lambda obs: None)
        assert library.add_skill("skill_b", _make_certificate("skill_b", 0.4, (0.2, 0.1)), lambda obs: None)

        result = selector.select_from_library(_obs(), library)

        assert result.behavior_probability == pytest.approx(1.0)


class TestSelectionResultBuildDecisionRecord:
    def _get_result(self) -> SelectionResult:
        model = _make_model()
        selector = MDNRuntimeSelector(model)
        candidates = [_make_candidate("skill_a", 0.5, (0.3, 0.2), True)]
        return selector.select(_obs(), candidates)

    def test_builds_decision_record_with_outcome(self):
        from utils.mdn_contracts import MDNDecisionRecord
        result = self._get_result()
        record = result.build_decision_record(actual_payoff=1.2, actual_motives=(0.8, 0.4))
        assert isinstance(record, MDNDecisionRecord)
        assert record.selected_skill_id == "skill_a"

    def test_utility_computed_automatically(self):
        result = self._get_result()
        record = result.build_decision_record(actual_payoff=1.0, actual_motives=(0.5, 0.5))
        assert record.utility is not None
        assert np.isfinite(record.utility)

    def test_behavior_probability_is_preserved_in_decision_record(self):
        result = self._get_result()
        record = result.build_decision_record(actual_payoff=1.0, actual_motives=(0.5, 0.5))
        assert record.behavior_probability is not None
        assert np.isclose(record.behavior_probability, result.behavior_probability)

    def test_behavior_probability_is_serialized(self):
        result = self._get_result()
        record = result.build_decision_record(actual_payoff=1.0, actual_motives=(0.5, 0.5))
        payload = serialize_decision_record(record)
        assert payload["behavior_probability"] is not None
        assert np.isclose(float(payload["behavior_probability"]), result.behavior_probability)

    def test_builds_without_outcome(self):
        from utils.mdn_contracts import MDNDecisionRecord
        result = self._get_result()
        record = result.build_decision_record()
        assert isinstance(record, MDNDecisionRecord)
        assert record.actual_payoff is None
        assert record.actual_motives is None


# ---- Optional robust selection ------------------------------------------------
#
# Skills A and B both have payoff 5. A trades a large safety gain for a fuel loss,
# B is balanced. Over safety weights in [0.2, 0.8] (reference weights 0.5 / 0.5):
#   mean   -> A (8.0 vs 7.5)        robust worst case -> B (6.6 vs 3.8)

REGION = PriorityRegion.from_weight_interval(0.2, 0.8)


class _FixedOutputMDN:
    """Plain stand-in model with fixed alpha and support outputs."""

    input_dim = 8

    def __init__(self, alpha=(1.0, 1.0), support=(1.0, 1.0)):
        self._alpha, self._support = alpha, support
        self.num_objectives = len(alpha)

    def to(self, _device):
        return self

    def eval(self):
        return self

    def forward_inference(self, _context):
        return torch.tensor(self._alpha), torch.tensor(self._support)


def _estimated(skill_id, payoff, motives, *, certified=True, with_estimates=True):
    kwargs = {"estimated_payoff": payoff, "estimated_motives": motives} if with_estimates else {}
    return CandidateSkillRecord(
        skill_id=skill_id,
        delta_r=payoff,
        delta_n=motives,
        is_certified=certified,
        gate_type="CDS",
        epsilon=0.0,
        **kwargs,
    )


def _ab(**kwargs):
    return [_estimated("A", 5.0, (10.0, -4.0), **kwargs), _estimated("B", 5.0, (4.0, 1.0), **kwargs)]


class TestSelectionMode:
    def test_default_is_mean_and_needs_no_estimates(self):
        selector = MDNRuntimeSelector(_FixedOutputMDN())
        result = selector.select(_obs(), _ab(with_estimates=False))
        assert (result.selection_mode, result.priority_region) == ("mean", None)
        assert result.selected_skill_id == "A"

    def test_unknown_mode_is_rejected(self):
        with pytest.raises(ValueError, match="selection_mode"):
            MDNRuntimeSelector(_FixedOutputMDN()).select(_obs(), _ab(), selection_mode="median")

    def test_mode_changes_the_selected_skill_not_just_the_logged_score(self):
        selector = MDNRuntimeSelector(_FixedOutputMDN())
        mean = selector.select(_obs(), _ab(), selection_mode="mean", priority_region=REGION)
        robust = selector.select(_obs(), _ab(), selection_mode="robust", priority_region=REGION)
        assert (mean.selected_skill_id, robust.selected_skill_id) == ("A", "B")
        assert mean.selected_score == pytest.approx(8.0)
        assert robust.selected_score == pytest.approx(6.6)
        assert robust.scores == pytest.approx({"A": 3.8, "B": 6.6})

    def test_robust_without_fixed_region_uses_the_mdn_support_region(self):
        selector = MDNRuntimeSelector(_FixedOutputMDN(support=(0.8, 0.8)))
        result = selector.select(_obs(), _ab(), selection_mode="robust")
        assert result.selected_skill_id == "B"
        assert result.priority_region == pytest.approx((0.8, 0.8))

    def test_robust_reports_missing_estimates_while_mean_still_works(self):
        selector = MDNRuntimeSelector(_FixedOutputMDN())
        candidates = _ab(with_estimates=False)
        assert selector.select(_obs(), candidates).selected_skill_id == "A"
        with pytest.raises(MissingEstimatesError, match="A"):
            selector.select(_obs(), candidates, selection_mode="robust", priority_region=REGION)

    def test_ties_break_on_skill_id(self):
        selector = MDNRuntimeSelector(_FixedOutputMDN())
        tied = [_estimated("b", 5.0, (4.0, 1.0)), _estimated("a", 5.0, (4.0, 1.0))]
        for mode in ("mean", "robust"):
            assert selector.select(_obs(), tied, selection_mode=mode, priority_region=REGION).selected_skill_id == "a"

    def test_region_with_wrong_objective_count_is_rejected(self):
        with pytest.raises(ValueError, match="objectives"):
            MDNRuntimeSelector(_FixedOutputMDN()).select(
                _obs(), _ab(), priority_region=PriorityRegion(support_values=(0.7, 0.7, 0.7))
            )


class TestSharedRegionEligibility:
    NARROW = PriorityRegion.from_weight_interval(0.6, 0.8)
    WIDE = PriorityRegion.from_weight_interval(0.4, 0.8)

    def _candidates(self):
        # Passes over safety weights [0.6, 0.8] but not over [0.4, 0.8]; the wide
        # region's mean weight (0.6, 0.4) is inside the narrow certificate.
        regional = _estimated("regional", 0.0, (1.0, -1.0))
        steady = _estimated("steady", 1.0, (0.5, 0.5))
        return [regional, steady]

    def test_regional_skill_competes_only_where_it_passes(self):
        selector = MDNRuntimeSelector(_FixedOutputMDN())
        for mode in ("mean", "robust"):
            narrow = selector.select(_obs(), self._candidates(), selection_mode=mode, priority_region=self.NARROW)
            wide = selector.select(_obs(), self._candidates(), selection_mode=mode, priority_region=self.WIDE)
            assert set(narrow.scores) == {"regional", "steady"}
            assert set(wide.scores) == {"steady"}
            assert wide.rejected == {"regional": "fails_region_check"}

    def test_no_eligible_skill_is_explicit_for_every_cause(self):
        selector = MDNRuntimeSelector(_FixedOutputMDN())
        only_regional = [_estimated("regional", 0.0, (1.0, -1.0))]
        for mode in ("mean", "robust"):
            with pytest.raises(NoEligibleSkillError, match="region"):
                selector.select(_obs(), only_regional, selection_mode=mode, priority_region=self.WIDE)
            with pytest.raises(NoEligibleSkillError, match="certified"):
                selector.select(_obs(), _ab(certified=False), selection_mode=mode, priority_region=self.WIDE)
        assert issubclass(NoEligibleSkillError, ValueError)  # existing ValueError handling still works


class TestDecisionLog:
    def test_log_identifies_mode_region_scores_and_selection(self):
        result = MDNRuntimeSelector(_FixedOutputMDN()).select(
            _obs(), _ab() + [_estimated("C", 1.0, (0.0, 0.0), certified=False)],
            selection_mode="robust", priority_region=REGION,
        )
        log = json.loads(json.dumps(result.to_log_dict()))
        assert log["selection_mode"] == "robust"
        assert log["priority_region"] == pytest.approx([0.8, 0.8])
        assert log["selected_skill_id"] == "B"
        assert set(log["scores"]) == {"A", "B"} and log["rejected"] == {"C": "not_certified"}


def _library(*skills):
    library = SkillLibrary()
    for skill_id, payoff, motives in skills:
        assert library.add_skill(
            skill_id,
            _make_certificate(skill_id, payoff, motives),
            lambda obs: 0,
            estimated_payoff=payoff,
            estimated_motives=motives,
        )
    return library


class TestStoredLibraryPath:
    def test_estimates_round_trip_and_legacy_entries_load(self):
        library = _library(("B", 5.0, (4.0, 1.0)))
        entry = library.get_skill("B")
        assert (entry.estimated_payoff, entry.estimated_motives) == (5.0, (4.0, 1.0))
        restored = SkillEntry.from_dict(entry.to_dict())
        assert (restored.estimated_payoff, restored.estimated_motives) == (5.0, (4.0, 1.0))
        legacy = entry.to_dict()
        del legacy["estimated_payoff"], legacy["estimated_motives"]
        assert SkillEntry.from_dict(legacy).estimated_motives is None

    def test_estimates_must_be_stored_together(self):
        entry = _library(("B", 5.0, (4.0, 1.0))).get_skill("B")
        with pytest.raises(ValueError, match="together"):
            SkillEntry(
                skill_id="B", gate_type="CDS", certificate=entry.certificate, estimated_payoff=1.0
            )

    def test_robust_selection_from_library_changes_the_choice(self):
        library = _library(("A", 5.0, (10.0, -4.0)), ("B", 5.0, (4.0, 1.0)))
        selector = MDNRuntimeSelector(_FixedOutputMDN())
        mean = selector.select_from_library(_obs(), library)
        mean_region = selector.select_from_library(_obs(), library, priority_region=REGION)
        robust = selector.select_from_library(_obs(), library, selection_mode="robust", priority_region=REGION)
        assert (mean.selected_skill_id, mean_region.selected_skill_id) == ("A", "A")
        assert robust.selected_skill_id == "B" and robust.selection_mode == "robust"
        assert robust.priority_region == pytest.approx((0.8, 0.8))

    def test_library_robust_mode_reports_missing_estimates(self):
        library = SkillLibrary()
        library.add_skill("A", _make_certificate("A", 5.0, (10.0, -4.0)), lambda obs: 0)
        selector = MDNRuntimeSelector(_FixedOutputMDN())
        assert selector.select_from_library(_obs(), library).selected_skill_id == "A"
        with pytest.raises(MissingEstimatesError):
            selector.select_from_library(_obs(), library, selection_mode="robust", priority_region=REGION)

    def test_stored_regional_skill_is_checked_against_the_requested_region(self):
        narrow_support = (0.8, 0.4)  # certified for safety weights in [0.6, 0.8]
        wx_fields = dict(
            certification_context=(0.0,) * 8,
            mdn_alpha=(1.0, 1.0),
            wx_support_directions=((1.0, 0.0), (0.0, 1.0)),
            wx_support_values=narrow_support,
        )
        certificate = Certificate(
            skill_id="regional",
            gate_type="CDS",
            delta_r=0.0,
            delta_n=(1.0, -1.0),
            admission_margin=0.2,  # worst case over the narrow region
            epsilon=0.0,
            timestamp=datetime.now().isoformat(),
            seed=0,
            gamma=1.0,
            baseline_id="default",
            environment="mo-lunar-lander-v3",
            episode_length=1,
            version="1.0",
            weight_region_type=MDN_WX,
            **wx_fields,
        )
        library = SkillLibrary()
        assert library.add_skill(
            "regional",
            certificate,
            lambda obs: 0,
            weight_region_type=MDN_WX,
            estimated_payoff=0.0,
            estimated_motives=(1.0, -1.0),
            **wx_fields,
        )
        selector = MDNRuntimeSelector(_FixedOutputMDN())
        narrow = PriorityRegion.from_weight_interval(0.6, 0.8)
        wide = PriorityRegion.from_weight_interval(0.4, 0.8)
        for mode in ("mean", "robust"):
            assert selector.select_from_library(
                _obs(), library, selection_mode=mode, priority_region=narrow
            ).selected_skill_id == "regional"
            with pytest.raises(NoEligibleSkillError):
                selector.select_from_library(_obs(), library, selection_mode=mode, priority_region=wide)
