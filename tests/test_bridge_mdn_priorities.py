"""The MetaMo-conditioned MDN: its constraints, its checkpoint, and its use by goal decomposition."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from bridge.mdn_context import MdnContext, observation_names
from bridge.mdn_priorities import (
    CHECKPOINT_VERSION,
    ContextualMdnPriorities,
    check_prediction,
    fit_normalisation,
)
from decomposition.mdn_priorities import MdnPriorities
from generator.mdn import MotiveDecompositionNetwork

OBJECTIVES = ("Safety", "Fuel")
STATE_NAMES = ("goal_self", "modulator_securing", "has_feedback")
NAMES = observation_names(4) + STATE_NAMES


def _model(seed: int = 0) -> ContextualMdnPriorities:
    torch.manual_seed(seed)
    network = MotiveDecompositionNetwork(input_dim=len(NAMES), num_objectives=2, hidden_dim=16, num_skills=1)
    rows = np.random.default_rng(seed).normal(size=(50, len(NAMES)))
    mean, scale = fit_normalisation(rows)
    return ContextualMdnPriorities(
        network, objectives=OBJECTIVES, feature_names=NAMES, mean=mean, scale=scale,
        metadata={"purpose": "test"},
    )


def _context(values) -> MdnContext:
    return MdnContext(names=NAMES, values=np.asarray(values, dtype=np.float64))


def test_predictions_meet_the_constraints():
    model = _model()
    rng = np.random.default_rng(1)
    inputs = np.concatenate(
        [
            rng.normal(size=(9000, len(NAMES))),
            rng.uniform(-1e6, 1e6, size=(990, len(NAMES))),
            np.full((5, len(NAMES)), 1e6),
            np.full((5, len(NAMES)), -1e6),
        ]
    )
    for row in inputs:
        prediction = model.predict(_context(row))
        assert np.all(np.isfinite(prediction.alpha)) and np.all(prediction.alpha > 0.0)
        assert np.all(prediction.support >= 0.0) and np.all(prediction.support <= 1.0)
        assert prediction.support.sum() >= 1.0 - 1e-6
        assert prediction.mean.sum() == pytest.approx(1.0)


def test_a_saved_checkpoint_predicts_the_same(tmp_path):
    model = _model()
    path = model.save(tmp_path / "mdn.pth")
    loaded = ContextualMdnPriorities.load(path, OBJECTIVES, feature_names=NAMES)
    row = _context(np.linspace(-1, 1, len(NAMES)))
    np.testing.assert_allclose(model.predict(row).alpha, loaded.predict(row).alpha)
    np.testing.assert_allclose(model.predict(row).support, loaded.predict(row).support)
    assert loaded.metadata == {"purpose": "test"}


def test_the_loader_refuses_bad_checkpoints(tmp_path):
    path = _model().save(tmp_path / "mdn.pth")
    original = torch.load(path, weights_only=False)

    def variant(name, **changes):
        checkpoint = {**original, **changes}
        for key, value in list(changes.items()):
            if value is None:
                del checkpoint[key]
        target = tmp_path / f"{name}.pth"
        torch.save(checkpoint, target)
        return target

    with pytest.raises(FileNotFoundError):
        ContextualMdnPriorities.load(tmp_path / "missing.pth", OBJECTIVES)
    with pytest.raises(ValueError, match="version '1.0'"):
        ContextualMdnPriorities.load(variant("old", checkpoint_version="1.0"), OBJECTIVES)
    with pytest.raises(ValueError, match="objectives"):
        ContextualMdnPriorities.load(path, ("Safety", "Fuel", "Mission"))
    with pytest.raises(ValueError, match="features"):
        ContextualMdnPriorities.load(path, OBJECTIVES, feature_names=NAMES[:-1])
    with pytest.raises(ValueError, match="features"):
        ContextualMdnPriorities.load(path, OBJECTIVES, feature_names=NAMES[::-1])
    with pytest.raises(ValueError, match="input size"):
        ContextualMdnPriorities.load(variant("size", feature_names=list(NAMES[:-1])), OBJECTIVES)
    with pytest.raises(ValueError, match="normalisation"):
        ContextualMdnPriorities.load(variant("nonorm", normalisation=None), OBJECTIVES)
    with pytest.raises(ValueError, match="normalisation"):
        ContextualMdnPriorities.load(
            variant("badnorm", normalisation={"mean": [0.0] * len(NAMES), "scale": [0.0] * len(NAMES)}),
            OBJECTIVES,
        )
    with pytest.raises(ValueError, match="names no input features"):
        ContextualMdnPriorities.load(variant("nonames", feature_names=None), OBJECTIVES)
    # Goal decomposition's loader takes only its own version, so it cannot load this one.
    with pytest.raises(ValueError, match="version"):
        MdnPriorities.load(path, OBJECTIVES)
    assert CHECKPOINT_VERSION == "2.0"


def test_an_input_with_other_features_is_refused():
    with pytest.raises(ValueError, match="differ"):
        _model().predict(MdnContext(names=observation_names(len(NAMES)), values=np.zeros(len(NAMES))))


def test_an_invalid_prediction_raises(monkeypatch):
    model = _model()

    def nan_output(context):
        return torch.tensor([float("nan"), 1.0]), torch.tensor([0.6, 0.6])

    monkeypatch.setattr(model.model.network, "forward_inference", nan_output)
    with pytest.raises(ValueError, match="positive and finite"):
        model.predict(_context(np.zeros(len(NAMES))))

    for alpha, support, message in (
        ((0.0, 1.0), (0.6, 0.6), "positive"),
        ((1.0, 1.0), (1.2, 0.6), r"\[0, 1\]"),
        ((1.0, 1.0), (0.4, 0.4), "sum to at least 1"),
        ((1.0, 1.0), (np.inf, 0.6), "finite"),
        ((1.0, 1.0, 1.0), (0.6, 0.6), "same objectives"),
    ):
        with pytest.raises(ValueError, match=message):
            check_prediction(alpha, support)


def test_inside_own_region():
    assert check_prediction((8.0, 2.0), (0.8, 0.3)).inside_own_region is True
    assert check_prediction((8.0, 2.0), (0.79, 0.3)).inside_own_region is False
    assert check_prediction((1.0, 9.0), (1.0, 0.2)).inside_own_region is False
    prediction = check_prediction((5.0, 5.0), (1.0, 0.6))
    assert prediction.inside_own_region is True
    assert prediction.contains((0.4, 0.6)) and not prediction.contains((0.3, 0.7))
    assert prediction.concentration == 10.0
    assert prediction.as_record()["mean"] == [0.5, 0.5]


def test_a_priority_source_for_goal_decomposition(monkeypatch):
    from decomposition.verifier import Priorities

    model = _model()
    state = {"values": [1.0, 0.5, 0.0]}
    source = model.priority_source(lambda: (STATE_NAMES, state["values"]), cvar_tail_level=0.1)

    monkeypatch.setattr(
        model.model.network, "forward_inference",
        lambda context: (torch.tensor([8.0, 2.0]), torch.tensor([0.9, 0.4])),
    )
    priorities = source(np.zeros(4))
    assert isinstance(priorities, Priorities)
    assert priorities.weights == pytest.approx((0.8, 0.2))
    assert priorities.region.support_values == pytest.approx((0.9, 0.4))
    assert priorities.region.context[-3:] == (1.0, 0.5, 0.0)

    monkeypatch.setattr(
        model.model.network, "forward_inference",
        lambda context: (torch.tensor([2.0, 8.0]), torch.tensor([1.0, 0.3])),
    )
    assert source(np.zeros(4)) is None, "a mean outside its own region is refused"


def test_normalisation_floors_constant_features():
    mean, scale = fit_normalisation(np.array([[1.0, 5.0], [3.0, 5.0]]))
    assert mean.tolist() == [2.0, 5.0]
    assert scale[0] == pytest.approx(1.0) and scale[1] > 0.0
