"""The MDN's input psi: the observation plus MetaMo's named state, all known before the decision."""

from __future__ import annotations

import numpy as np
import pytest

from bridge._loader import is_available
from bridge.governor import FakeGovernor
from bridge.mdn_context import MdnContext, build_mdn_context, observation_names
from bridge.protocol import GovernorSignal, SkillOutcome

needs_metamo = pytest.mark.skipif(
    not is_available(), reason="MetaMo checkout not found (see bridge/_loader.py for search paths)"
)

GOALS = ("individuation", "transcendence", "help", "curiosity", "novelty", "self", "ethical", "social")
MODULATORS = ("valence", "arousal", "approach", "resolution", "threshold", "securing")
FEEDBACK = (
    "feedback_novelty",
    "feedback_conduciveness",
    "feedback_risk",
    "feedback_effort",
    "feedback_admitted",
    "has_feedback",
)
SIGNAL = GovernorSignal(weights=np.array([0.5, 0.5]), pds_epsilon=0.1, cvar_tail_level=0.1)


def _metamo():
    from env.lunar_lander_metamo import make_lunar_lander_governor

    return make_lunar_lander_governor(payoff_scale=100.0, motive_scale=200.0)


@needs_metamo
def test_features_are_named_and_ordered():
    governor = _metamo()
    context = build_mdn_context(np.zeros(8), governor)
    expected = (
        observation_names(8)
        + tuple(f"goal_{g}" for g in GOALS)
        + tuple(f"modulator_{m}" for m in MODULATORS)
        + FEEDBACK
    )
    assert context.names == expected
    assert len(context.names) == 28
    np.testing.assert_array_equal(context.values[8:16], governor.state.G)
    np.testing.assert_array_equal(context.values[16:22], governor.state.M)


@needs_metamo
def test_first_step_has_no_feedback():
    _, values = _metamo().context_features()
    assert values[-6:].tolist() == [0.0] * 6


@needs_metamo
def test_features_are_read_before_the_outcome():
    """psi read before a step holds the previous outcome's appraisal, never this step's."""
    governor = _metamo()
    crash = SkillOutcome(delta_r=-100.0, delta_n=np.array([-200.0, -10.0]), admitted=False, risk=1.0)
    landing = SkillOutcome(delta_r=200.0, delta_n=np.array([250.0, -50.0]), admitted=True, risk=0.1)

    before_first = build_mdn_context(np.zeros(8), governor).values
    governor.step(crash)
    first_stimulus = governor.last_stimulus
    before_second = build_mdn_context(np.zeros(8), governor).values
    governor.step(landing)

    assert before_first[-6:].tolist() == [0.0] * 6
    assert before_second[-6:].tolist() == pytest.approx(
        [first_stimulus.novelty, first_stimulus.conduciveness, first_stimulus.risk,
         first_stimulus.effort, 0.0, 1.0]
    )
    assert governor.last_stimulus != first_stimulus, "the second outcome was appraised after psi was read"


def test_invalid_inputs_raise():
    names = ("goal_a", "modulator_b")
    governor = FakeGovernor([SIGNAL], features=[(names, [0.5, 0.5])])
    assert build_mdn_context(np.zeros(3), governor).names == observation_names(3) + names

    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            build_mdn_context(np.array([0.0, bad, 0.0]), governor)
    with pytest.raises(ValueError, match="finite"):
        build_mdn_context(np.zeros(3), FakeGovernor([SIGNAL], features=[(names, [0.5, np.nan])]))
    with pytest.raises(ValueError, match="empty"):
        build_mdn_context(np.zeros(0), governor)
    with pytest.raises(ValueError, match="differ"):
        build_mdn_context(np.zeros(3), governor, expected_names=observation_names(4) + names)
    with pytest.raises(ValueError, match="different order"):
        build_mdn_context(np.zeros(3), governor, expected_names=observation_names(3) + names[::-1])
    with pytest.raises(ValueError, match="names for"):
        MdnContext(names=("a",), values=np.zeros(2))
    with pytest.raises(AttributeError, match="no context features"):
        build_mdn_context(np.zeros(3), FakeGovernor([SIGNAL]))

    class NoFeatures:
        def signal(self):
            return SIGNAL

    with pytest.raises(TypeError, match="context_features"):
        build_mdn_context(np.zeros(3), NoFeatures())


def test_the_context_cannot_be_changed_after_it_is_built():
    context = MdnContext(names=("a", "b"), values=np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        context.values[0] = 5.0
