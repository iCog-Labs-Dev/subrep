"""The MDN mode: weights from a MetaMo-conditioned MDN, budgets from MetaMo, the guard first.

The MDN here is scripted: it predicts a fixed concentration and support, so each
case's admissions are exact. The pipeline is the real one.
"""

from __future__ import annotations

from typing import Any, List

import numpy as np
import pytest
import torch

from bridge._loader import is_available
from bridge.controller import MetaMoController
from bridge.epsilon_scale import TASK_FAILURE, EpsilonScale
from bridge.governor import FakeGovernor
from bridge.mdn_context import observation_names
from bridge.mdn_controller import (
    MDN_MODES,
    MdnConditionedController,
    direct_pipeline,
    mdn_pipeline,
)
from bridge.mdn_priorities import check_prediction
from bridge.protocol import GovernorSignal, SkillOutcome
from utils.mdn_contracts import CandidateSkillRecord

OBJECTIVES = ("Safety", "Fuel")
STATE_NAMES = ("goal_self", "modulator_securing")
OBSERVATION = np.zeros(3, dtype=np.float32)
BASELINE = {"baseline_payoff": 0.0, "seed": 7}
# Unit 1 makes the PDS tolerance equal to epsilon; the floor turns the guard on.
SCALE = EpsilonScale(unit=1.0, payoff_floor=0.0)


class ScriptedModel:
    device = "cpu"

    def __init__(self, alpha, support) -> None:
        self.alpha, self.support = alpha, support
        self.inputs: List[np.ndarray] = []

    def forward_inference(self, context):
        self.inputs.append(np.asarray(context.detach().cpu().numpy()).copy())
        return torch.tensor(self.alpha, dtype=torch.float32), torch.tensor(self.support, dtype=torch.float32)


class ScriptedMdn:
    """Duck-types ContextualMdnPriorities with a fixed prediction."""

    objectives = OBJECTIVES
    feature_names = observation_names(3) + STATE_NAMES

    def __init__(self, alpha, support) -> None:
        self.model = ScriptedModel(alpha, support)
        self.predicted = 0

    def predict(self, context):
        context.check_names(self.feature_names)
        self.predicted += 1
        return check_prediction(self.model.alpha, self.model.support)


def _signal(weights=(0.2, 0.8), epsilon=0.0, tail=0.1) -> GovernorSignal:
    return GovernorSignal(weights=np.asarray(weights, dtype=np.float64), pds_epsilon=epsilon, cvar_tail_level=tail)


def _governor(*signals) -> FakeGovernor:
    signals = signals or (_signal(),)
    return FakeGovernor(list(signals), features=[(STATE_NAMES, [0.3, 0.6])])


def _candidate(skill_id, delta_r, delta_n) -> CandidateSkillRecord:
    return CandidateSkillRecord(
        skill_id=skill_id,
        delta_r=float(delta_r),
        delta_n=tuple(float(v) for v in delta_n),
        is_certified=False,
        gate_type="PDS",
        metadata={},
    )


def _controller(mdn, governor=None, mode="mdn") -> MdnConditionedController:
    return MdnConditionedController(
        governor or _governor(),
        mdn_pipeline(mdn, mode=mode, cvar_samples=200),
        mdn=mdn,
        fallback_pipeline=direct_pipeline(mdn, cvar_samples=200),
        seed=1,
        epsilon_scale=SCALE,
    )


def _step(controller, candidates, flown: list = None):
    flown = [] if flown is None else flown

    def outcome_for(selected):
        flown.append(None if selected is None else selected.skill_id)
        return SkillOutcome(delta_r=0.0, delta_n=np.zeros(2), admitted=selected is not None)

    return controller.step(
        context=OBSERVATION, candidate_skills=candidates, baseline_stats=BASELINE,
        outcome_for=outcome_for, seed=1,
    )


def _verdicts(controller):
    return {r.skill_id: r.metadata.get("gate_verdicts") for r in controller.last_records}


SAFETY_SKILL = ("safety_skill", 1.0, (1.0, 0.0))
FUEL_SKILL = ("fuel_skill", 1.0, (0.0, 1.0))
TRADEOFF = ("tradeoff", 0.0, (1.0, -1.0))  # full-simplex worst case -1


def test_the_default_controller_is_unchanged():
    """No MDN input reaches the pipeline, and the step records no prediction."""
    calls: List[dict] = []

    class SpyPipeline:
        def certify_candidate_skills(self, **kwargs: Any):
            calls.append(kwargs)
            return [r for r in kwargs["candidate_skills"]]

    controller = MetaMoController(_governor(), SpyPipeline(), seed=1, epsilon_scale=SCALE)
    record = _step(controller, [_candidate(*SAFETY_SKILL)])
    assert calls and all("mdn_context" not in call for call in calls)
    assert record.mdn is None
    assert controller._signal_for(OBSERVATION) == (controller.governor.signal(), None, None)


def test_mdn_mode_selects_by_the_mean():
    mdn = ScriptedMdn(alpha=(9.0, 1.0), support=(1.0, 1.0))
    controller = _controller(mdn)
    record = _step(controller, [_candidate(*SAFETY_SKILL), _candidate(*FUEL_SKILL)])
    # MetaMo's weights (0.2, 0.8) would pick the fuel skill; the mean (0.9, 0.1) picks the safety one.
    assert record.selected_skill_id == "safety_skill"
    assert record.weights.tolist() == pytest.approx([0.9, 0.1])
    assert record.mdn["metamo_weights"] == [0.2, 0.8]
    assert record.mdn["refused"] is False
    assert record.mdn["psi"] == [0.0, 0.0, 0.0, 0.3, 0.6]
    assert all(np.allclose(x, record.mdn["psi"]) for x in mdn.model.inputs), "the pipeline's MDN input is psi"


def test_mdn_mode_keeps_metamos_budgets():
    controller = _controller(ScriptedMdn(alpha=(9.0, 1.0), support=(1.0, 1.0)), _governor(_signal(epsilon=0.3, tail=0.07)))
    record = _step(controller, [_candidate(*SAFETY_SKILL)])
    assert (record.pds_epsilon, record.cvar_tail_level, record.pds_tolerance) == (0.3, 0.07, 0.3)


def test_the_guard_rejects_before_cvar():
    mdn = ScriptedMdn(alpha=(9.0, 1.0), support=(1.0, 1.0))
    controller = _controller(mdn)
    crash = _candidate("crash", -5.0, (100.0, 100.0))  # own payoff -5: fails the task, whatever CVaR says
    record = _step(controller, [crash])
    (rejected,) = controller.last_records
    assert rejected.is_certified is False
    assert rejected.metadata["rejection_reason"] == TASK_FAILURE
    assert "gate_verdicts" not in rejected.metadata, "it never reached the pipeline's gates"
    assert record.selected_skill_id is None


def test_cvar_can_admit_a_pds_rejected_skill():
    controller = _controller(ScriptedMdn(alpha=(1000.0, 1.0), support=(1.0, 1.0)))
    record = _step(controller, [_candidate(*TRADEOFF)])
    assert record.selected_skill_id == "tradeoff"
    assert _verdicts(controller)["tradeoff"] == {"pds": False, "cvar": True}


def test_the_full_simplex_setting_uses_full_simplex_pds():
    """Region (Fuel weight at most 0.2): worst case 0.8 - 0.2 = 0.6, so region PDS admits."""
    region, full = (
        _controller(ScriptedMdn(alpha=(9.0, 1.0), support=(1.0, 0.2)), mode=mode)
        for mode in ("mdn", "mdn_full_simplex")
    )
    _step(region, [_candidate(*TRADEOFF)])
    _step(full, [_candidate(*TRADEOFF)])
    assert _verdicts(region)["tradeoff"]["pds"] is True
    assert _verdicts(full)["tradeoff"]["pds"] is False

    selection_only = _controller(ScriptedMdn(alpha=(9.0, 1.0), support=(1.0, 0.2)), mode="mdn_selection")
    record = _step(selection_only, [_candidate(*TRADEOFF)])
    assert _verdicts(selection_only)["tradeoff"] == {"pds": False}
    assert record.selected_skill_id is None
    assert set(MDN_MODES) == {"mdn", "mdn_full_simplex", "mdn_selection"}


def test_a_refusal_falls_back_to_the_direct_mapping():
    """Mean (0.1, 0.9) with Fuel's support at 0.2: outside its own region."""
    mdn = ScriptedMdn(alpha=(1.0, 9.0), support=(1.0, 0.2))
    controller = _controller(mdn)
    record = _step(controller, [_candidate(*SAFETY_SKILL), _candidate(*FUEL_SKILL), _candidate(*TRADEOFF)])
    assert record.mdn["refused"] is True
    assert record.weights.tolist() == [0.2, 0.8], "MetaMo's weights"
    assert record.selected_skill_id == "fuel_skill"
    verdicts = _verdicts(controller)
    assert verdicts["tradeoff"] == {"pds": False}, "full-simplex PDS, no CVaR"
    assert mdn.model.inputs == [], "the MDN mode's pipeline was not used"
    assert controller.pipeline is not controller.fallback_pipeline


def test_changed_risk_budgets_change_admissions():
    mdn = ScriptedMdn(alpha=(5.0, 5.0), support=(1.0, 1.0))
    governor = _governor(_signal(epsilon=0.0), _signal(epsilon=0.5))
    controller = _controller(mdn, governor, mode="mdn_selection")
    near = ("near", 0.0, (0.2, -0.3))  # worst case -0.3: in at tolerance 0.5, out at 0
    first = _step(controller, [_candidate(*near)])
    second = _step(controller, [_candidate(*near)])
    assert (first.admitted_count, second.admitted_count) == (0, 1)


def test_no_admission_abstains_and_feeds_back():
    controller = _controller(ScriptedMdn(alpha=(1.0, 1000.0), support=(1.0, 1.0)))
    flown: list = []
    record = _step(controller, [_candidate("bad", 0.0, (-1.0, -1.0))], flown)
    assert record.selected_skill_id is None
    assert flown == [None]
    assert controller.governor.observed[-1].admitted is False


@pytest.mark.skipif(not is_available(), reason="MetaMo checkout not found")
def test_metamo_appraises_with_its_own_weights():
    from bridge.stimulus import build_stimulus_values
    from env.lunar_lander_metamo import make_lunar_lander_governor

    governor = make_lunar_lander_governor(payoff_scale=100.0, motive_scale=200.0)
    names, _ = governor.context_features()

    class MetaMoMdn(ScriptedMdn):
        feature_names = observation_names(3) + tuple(names)

    controller = _controller(MetaMoMdn(alpha=(1.0, 9.0), support=(1.0, 1.0)), governor)
    metamo_weights = governor.signal().weights
    outcome = SkillOutcome(delta_r=50.0, delta_n=np.array([150.0, -60.0]), admitted=True)
    record = controller.step(
        context=OBSERVATION, candidate_skills=[_candidate(*SAFETY_SKILL)], baseline_stats=BASELINE,
        outcome_for=lambda selected: outcome, seed=1,
    )
    assert record.weights.tolist() == pytest.approx([0.1, 0.9]), "SubRep selected with the MDN mean"
    own = build_stimulus_values(outcome, weights=metamo_weights, payoff_scale=100.0, motive_scale=200.0)
    mean = build_stimulus_values(outcome, weights=record.weights, payoff_scale=100.0, motive_scale=200.0)
    assert governor.last_stimulus == own
    assert own != mean, "the two weightings appraise this outcome differently"



def test_repeated_starts_get_the_same_verdicts():
    """A start seen before is judged exactly as the first time, in the selection mode and the fallback.

    Each case selects with Safety-heavy weights (0.9, 0.1), which the pipeline
    records for the start. The trade-off skill fails over the full simplex
    (worst case -1) but would pass over that recorded weight alone (+0.8), so
    without the full-simplex check it would be admitted from the second step on.
    """
    cases = (
        ("mdn_selection", ScriptedMdn(alpha=(9.0, 1.0), support=(1.0, 1.0)), _governor()),
        # Refused on every step (mean outside its region): the fallback runs, with MetaMo's weights.
        ("mdn", ScriptedMdn(alpha=(1.0, 9.0), support=(1.0, 0.2)), _governor(_signal(weights=(0.9, 0.1)))),
    )
    for mode, mdn, governor in cases:
        controller = _controller(mdn, governor, mode=mode)
        candidates = [_candidate(*SAFETY_SKILL), _candidate(*TRADEOFF)]
        _step(controller, candidates)
        first = {r.skill_id: (r.is_certified, r.admission_margin) for r in controller.last_records}
        assert first["tradeoff"][0] is False, mode
        for _ in range(3):
            _step(controller, candidates)
            assert {r.skill_id: (r.is_certified, r.admission_margin) for r in controller.last_records} == first, mode


def test_every_full_simplex_pipeline_checks_the_full_simplex_on_every_call():
    mdn = ScriptedMdn(alpha=(5.0, 5.0), support=(1.0, 1.0))
    settings = {mode: mdn_pipeline(mdn, mode=mode, cvar_samples=200).config for mode in MDN_MODES}
    assert settings["mdn"].pds_over_mdn_support and not settings["mdn"].pds_over_full_simplex
    assert settings["mdn_full_simplex"].pds_over_full_simplex
    assert settings["mdn_selection"].pds_over_full_simplex
    assert direct_pipeline(mdn, cvar_samples=200).config.pds_over_full_simplex


def test_build_metamo_controller():
    from bridge.mdn_controller import build_metamo_controller

    mdn = ScriptedMdn(alpha=(5.0, 5.0), support=(1.0, 1.0))
    direct = build_metamo_controller(_governor(), mode="direct", pipeline=direct_pipeline(mdn, cvar_samples=200))
    assert type(direct) is MetaMoController
    conditioned = build_metamo_controller(_governor(), mode="mdn", mdn=mdn, cvar_samples=200, seed=3)
    assert isinstance(conditioned, MdnConditionedController)
    assert conditioned.pipeline.config.cvar_seed == 3 and conditioned.fallback_pipeline.config.pds_over_full_simplex
    with pytest.raises(ValueError, match="needs a MetaMo-conditioned MDN"):
        build_metamo_controller(_governor(), mode="mdn")
    with pytest.raises(ValueError, match="needs a pipeline"):
        build_metamo_controller(_governor(), mode="direct")
    with pytest.raises(ValueError, match="mode must be one of"):
        build_metamo_controller(_governor(), mode="other")
