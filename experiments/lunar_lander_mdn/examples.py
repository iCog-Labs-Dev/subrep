"""Controlled examples: how the trained MDN responds when one piece of MetaMo's state changes.

On one start that no split uses (`EXAMPLE_START`), from MetaMo's starting state:

* **Securing sweep:** the Securing modulator alone moves from 0.5 to 0.95.
* **Self-goal sweep:** the Self goal alone moves from 0.3 to 1.3.
* **Crash, then recovery:** a real MetaMo governor is fed five crashes, then
  five landings, and the MDN reads its state before each.

MetaMo's own mapping raises the Safety weight in both sweeps (Securing gain
+0.50 and Self affinity 0.60 on Safety, env/lunar_lander_metamo.py), so the
MDN's mean Safety weight should rise too. Each row shows MetaMo's weight, the
MDN's mean, concentration and region, and, when the start's candidates are
given, which skills the MDN mode admits and selects.

Feedback alone is not swept with goals and modulators held fixed: MetaMo's
weight depends on G and M, and feedback acts only through the next step's M.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bridge.budget import compute_budgets  # noqa: E402
from bridge.governor import FakeGovernor  # noqa: E402
from bridge.mdn_context import build_mdn_context  # noqa: E402
from bridge.protocol import GovernorSignal, SkillOutcome  # noqa: E402
from env.lunar_lander_metamo import lunar_lander_weights  # noqa: E402

EXAMPLE_START = 400000
SECURING = np.round(np.linspace(0.5, 0.95, 10), 3)
SELF_GOAL = np.round(np.linspace(0.3, 1.3, 11), 3)


def start_observation(seed: int = EXAMPLE_START) -> np.ndarray:
    """The start observation, from a reset only: no flight."""
    from env.lunar_lander_wrapper import SubRepEnv

    env = SubRepEnv(seed=seed)
    try:
        observation = env.reset(seed=seed)
        observation = observation[0] if isinstance(observation, tuple) else observation
    finally:
        env.close()
    return np.asarray(observation, dtype=np.float64)


def _with(names: Sequence[str], values: np.ndarray, name: str, value: float) -> np.ndarray:
    changed = np.array(values, dtype=np.float64)
    changed[list(names).index(name)] = float(value)
    return changed


def _metamo_signal(names: Sequence[str], values: np.ndarray, cvar_samples: int) -> GovernorSignal:
    goals = np.array([values[i] for i, n in enumerate(names) if n.startswith("goal_")])
    modulators = np.array([values[i] for i, n in enumerate(names) if n.startswith("modulator_")])
    get = {n: values[i] for i, n in enumerate(names)}
    epsilon, tail = compute_budgets(securing=get["modulator_securing"], threshold=get["modulator_threshold"],
                                    approach=get["modulator_approach"], n_samples=cvar_samples)
    return GovernorSignal(weights=lunar_lander_weights(goals, modulators), pds_epsilon=epsilon,
                          cvar_tail_level=tail)


def _row(label: str, value: float, model: Any, observation: np.ndarray, names: Sequence[str],
         values: np.ndarray, settings: Dict[str, Any], start: Optional[tuple]) -> Dict[str, Any]:
    signal = _metamo_signal(names, values, int(settings["cvar_samples"]))
    governor = FakeGovernor([signal], features=[(names, values)])
    prediction = model.predict(build_mdn_context(observation, governor, expected_names=model.feature_names))
    row = {
        label: float(value),
        "metamo_safety_weight": float(signal.weights[0]),
        "mdn_safety_weight": float(prediction.mean[0]),
        "mdn_concentration": prediction.concentration,
        "mdn_support": [float(v) for v in prediction.support],
        "mdn_inside_own_region": prediction.inside_own_region,
        "pds_epsilon": float(signal.pds_epsilon),
    }
    if start is not None:
        row.update(_decide(model, governor, observation, start, settings))
    return row


def _decide(model: Any, governor: Any, observation: np.ndarray, start: tuple,
            settings: Dict[str, Any]) -> Dict[str, Any]:
    """What the MDN mode admits and selects on the example start, under this state."""
    from bridge.mdn_controller import MdnConditionedController, direct_pipeline, mdn_pipeline
    from env.lunar_lander_metamo import lunar_lander_epsilon_scale

    baseline_stats, records = start
    controller = MdnConditionedController(
        governor, mdn_pipeline(model, mode="mdn", cvar_samples=int(settings["cvar_samples"]),
                               cvar_seed=int(settings["torch_seed"])), mdn=model,
        fallback_pipeline=direct_pipeline(model, cvar_samples=int(settings["cvar_samples"])),
        seed=int(settings["torch_seed"]), epsilon_scale=lunar_lander_epsilon_scale())
    record = controller.step(
        context=observation, candidate_skills=records, baseline_stats=baseline_stats,
        outcome_for=lambda selected: SkillOutcome(delta_r=0.0, delta_n=np.zeros(2), admitted=False),
        seed=int(settings["torch_seed"]))
    verdicts = {r.skill_id: (r.metadata or {}).get("gate_verdicts") for r in controller.last_records if r.is_certified}
    return {
        "admitted": sorted(verdicts),
        "cvar_only": sorted(k for k, v in verdicts.items() if v and v.get("pds") is False),
        "selected": record.selected_skill_id,
    }


def sweeps(model: Any, settings: Dict[str, Any], observation: np.ndarray,
           start: Optional[tuple] = None) -> Dict[str, List[Dict[str, Any]]]:
    """The two single-input sweeps from MetaMo's starting state."""
    from experiments.lunar_lander_mdn.loop import make_governor

    names, values = make_governor(settings).context_features()
    return {
        "securing": [_row("securing", s, model, observation, names,
                          _with(names, values, "modulator_securing", s), settings, start) for s in SECURING],
        "self_goal": [_row("self_goal", g, model, observation, names,
                           _with(names, values, "goal_self", g), settings, start) for g in SELF_GOAL],
    }


def crash_then_recovery(model: Any, settings: Dict[str, Any], observation: np.ndarray,
                        crash: SkillOutcome, landing: SkillOutcome) -> List[Dict[str, Any]]:
    """Five crashes, then five landings, through a real governor; the MDN reads its state before each."""
    from experiments.lunar_lander_mdn.loop import make_governor

    governor = make_governor(settings)
    rows = []
    for k, outcome in enumerate([crash] * 5 + [landing] * 5):
        prediction = model.predict(build_mdn_context(observation, governor, expected_names=model.feature_names))
        rows.append({
            "step": k,
            "next_outcome": "crash" if outcome is crash else "landing",
            "securing": float(governor.modulator_summary()["securing"]),
            "metamo_safety_weight": float(governor.signal().weights[0]),
            "mdn_safety_weight": float(prediction.mean[0]),
            "mdn_concentration": prediction.concentration,
            "mdn_support": [float(v) for v in prediction.support],
        })
        governor.step(outcome)
    return rows


def example_outcomes(cache: Any, seed: int = EXAMPLE_START) -> tuple:
    """A crash (the noop) and a landing (the first candidate that lands) on the example start."""
    from env.lunar_lander_rollout import episode_outcome

    def outcome(skill_id: str, admitted: bool) -> SkillOutcome:
        delta_r, delta_n, info = cache.execute(skill_id, seed)
        return episode_outcome(delta_r, delta_n, info, admitted=admitted, task_risk=True)

    landing = next(skill for skill in cache.data["candidate_ids"]
                   if cache.execute(skill, seed)[2].get("landing_success"))
    return outcome("noop", False), outcome(landing, True)
