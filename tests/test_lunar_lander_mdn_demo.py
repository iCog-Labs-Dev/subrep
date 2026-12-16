"""The LunarLander MetaMo demo's two modes: the MDN mode (the default) and the direct mapping.

The MDN mode needs the MetaMo-conditioned MDN (models/lunar_metamo_mdn.pth) and
runs the setup it was trained with: MetaMo's governor, the epsilon scale on,
the task risk and the training appraisal scales. A missing or incompatible
checkpoint, or an option that contradicts the mode, stops the run with a usage
error naming --mode direct. Each test flies a few `ci` (and `ppo`) episodes.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

import demo.run_lunar_lander_metamo as lunar_demo
from bridge._loader import is_available

pytestmark = pytest.mark.skipif(
    not is_available(), reason="MetaMo checkout not found (see bridge/_loader.py for search paths)"
)

REPO = Path(__file__).resolve().parents[1]
TRAINING_SCALES = (114.28571428571429, 232.1555734361921)


def _run(argv, tmp_path, name="run"):
    path = tmp_path / f"{name}.json"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = lunar_demo.main([*argv, "--json-out", str(path)])
    assert code == 0
    return json.loads(path.read_text(encoding="utf-8")), out.getvalue()


def _usage_error(argv, capsys) -> str:
    with pytest.raises(SystemExit) as raised:
        lunar_demo.parse_args(argv)
    assert raised.value.code == 2
    return capsys.readouterr().err


def test_the_default_mode_is_the_mdn(tmp_path):
    data, output = _run(["--candidates", "ci", "--steps", "2"], tmp_path)
    assert data["config"]["mode"] == "mdn"
    assert data["config"]["mdn_checkpoint"]["sha256"]
    assert data["config"]["risk"] == "task" and "epsilon_scale" in data["config"]
    assert "mode: MDN (default)" in output
    for step in data["steps"]:
        prediction = step["mdn_prediction"]
        assert len(prediction["psi"]) == 28
        if not prediction["refused"]:
            assert step["signal"]["weights"] == pytest.approx(prediction["mean"]), "SubRep selects with the MDN mean"


@pytest.mark.parametrize("candidates, steps", [("ci", 3), ("ppo", 2)])
def test_mdn_mode_end_to_end(tmp_path, candidates, steps):
    if candidates == "ppo" and not lunar_demo.PILOT_CHECKPOINT.is_file():
        pytest.skip("the PPO checkpoint is not present")
    data, output = _run(["--candidates", candidates, "--steps", str(steps)], tmp_path)
    assert len(data["steps"]) == steps
    for step in data["steps"]:
        assert set(step["mdn_prediction"]) >= {"mean", "support", "refused", "metamo_weights", "psi"}
        for c in step["candidates"]:
            assert "admission_route" in c
            if c["admitted"]:
                assert c["admission_route"] in ("PDS", "CVAR")
    assert "mdn_refused_steps" in data["summary"] and "admitted_by_route" in data["summary"]
    assert " ref " in output


def test_direct_mode_end_to_end(tmp_path):
    """The direct mapping, explicitly: no MDN-mode fields, and the same run as an explicit controller."""
    argv = ["--mode", "direct", "--candidates", "ci", "--steps", "3", "--epsilon-scale", "on", "--risk", "task"]
    data, output = _run(argv, tmp_path, "direct")
    assert "mode" not in data["config"] and "mdn_checkpoint" not in data["config"]
    assert all("mdn_prediction" not in s for s in data["steps"])
    assert all("admission_route" not in c for s in data["steps"] for c in s["candidates"])
    assert "mode: MDN" not in output and " ref " not in output
    again, _ = _run(argv, tmp_path, "direct_again")
    assert again["steps"] == data["steps"], "the direct mode is reproducible"


def test_a_missing_or_incompatible_checkpoint_stops_with_a_clear_error(tmp_path, capsys):
    message = _usage_error(["--mdn-checkpoint", str(tmp_path / "missing.pth")], capsys)
    assert "no MetaMo-conditioned MDN" in message and "--mode direct" in message

    # The observation-only MDN goal decomposition uses: version 1.0.
    message = _usage_error(["--mdn-checkpoint", str(REPO / "models" / "lunar_mdn.pth")], capsys)
    assert "version" in message and "--mode direct" in message

    # A version 2.0 checkpoint trained on other inputs.
    from bridge.mdn_priorities import ContextualMdnPriorities
    from generator.mdn import MotiveDecompositionNetwork

    names = tuple(f"feature_{i}" for i in range(28))
    other = ContextualMdnPriorities(
        MotiveDecompositionNetwork(input_dim=28, num_objectives=2, hidden_dim=8, num_skills=1),
        objectives=("Safety", "Fuel"), feature_names=names, mean=np.zeros(28), scale=np.ones(28),
    )
    path = other.save(tmp_path / "other.pth")
    message = _usage_error(["--mdn-checkpoint", str(path)], capsys)
    assert "features" in message and "--mode direct" in message


@pytest.mark.parametrize("option", [
    ["--governor", "fixed"],
    ["--epsilon-scale", "off"],
    ["--risk", "motive"],
    ["--gates", "cvar"],
    ["--cvar"],
    ["--mdn", str(REPO / "models" / "lunar_mdn.pth")],
])
def test_mdn_mode_refuses_contradicting_options(option, capsys):
    message = _usage_error(option, capsys)
    assert "cannot be used in the MDN mode" in message and "--mode direct" in message


def test_the_same_options_run_in_the_direct_mode():
    for option in (["--governor", "fixed"], ["--epsilon-scale", "off"], ["--risk", "motive"], ["--gates", "cvar"]):
        assert lunar_demo.parse_args(["--mode", "direct", *option]).mode == "direct"


def test_mdn_mode_uses_the_training_appraisal_scales():
    args = lunar_demo.parse_args([])
    assert args.appraisal_scales == pytest.approx(TRAINING_SCALES)
    assert args.appraisal_scales_source == "checkpoint"
    given = lunar_demo.parse_args(["--appraisal-scales", "100,200"])
    assert given.appraisal_scales == (100.0, 200.0) and given.appraisal_scales_source == "given"
    assert lunar_demo.parse_args(["--mode", "direct"]).appraisal_scales is None


def test_the_finished_evaluations_still_run_the_direct_mapping():
    from experiments.lunar_lander_adaptive.run_evaluation import demo_argv, load_settings

    settings = load_settings(REPO / "experiments" / "lunar_lander_adaptive" / "frozen_settings.json")
    for fixed in (False, True):
        argv = demo_argv(settings, 10000, fixed=fixed)
        assert argv[:2] == ["--mode", "direct"]
        assert lunar_demo.parse_args(argv).mode == "direct"
