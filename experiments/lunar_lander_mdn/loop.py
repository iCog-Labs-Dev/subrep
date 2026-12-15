"""What collection, training and the comparison share: settings, episode caches, and one sequence runner.

A sequence is ten decisions on consecutive starts with a fresh governor,
pipeline and controller. Feedback carries over within it, never across.
Every flight comes from an `EpisodeCache` (experiments/lunar_lander_adaptive/
cache.py), so a sequence flies nothing live and any arm's outcome on any start
is known.

Each step record holds what the decision saw (psi, read before the decision;
MetaMo's weights and budgets; the MDN's prediction when there is one), what
it decided (every candidate's verdict, and its gate verdicts when recorded),
what flew, and how every candidate did on the unseen start s + offset.

Forcing a flight exists only here, for collection: `forced_noop_steps` flies
the noop on a sequence's first steps whatever SubRep selected, and the record
says so. The comparison runner never passes it.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import demo.run_lunar_lander_metamo as lunar_demo  # noqa: E402
from bridge.controller import MetaMoController  # noqa: E402
from bridge.governor import FakeGovernor  # noqa: E402
from bridge.mdn_context import build_mdn_context  # noqa: E402
from bridge.protocol import GovernorSignal  # noqa: E402
from env.lunar_lander_metamo import (  # noqa: E402
    LUNAR_LANDER_EPSILON_UNIT,
    LUNAR_LANDER_INITIAL_GOALS,
    LUNAR_LANDER_PAYOFF_FLOOR,
    lunar_lander_epsilon_scale,
    make_lunar_lander_governor,
)
from env.lunar_lander_rollout import NOOP_BASELINE, episode_outcome  # noqa: E402
from experiments.lunar_lander_adaptive.cache import EpisodeCache  # noqa: E402

SPLITS = ("training", "validation", "final")
DEVELOPMENT_SPLITS = ("training", "validation")
REGIMES = ("natural", "varied_goals", "sustained_caution", "recovery")
ARMS = ("direct", "mdn", "mdn_full_simplex", "mdn_selection", "fixed")
G_MAX = 2.0  # MetaMo's goal ceiling (external/metamo/core/config.py:13)
REQUIRED = (
    "candidates", "appraisal_scales", "risk", "epsilon_scale", "torch_seed", "cvar_samples",
    "held_out_execution_offset", "sequence_length", "seeds", "regimes", "regime_seed", "training",
    "selection_rule", "coverage", "checkpoint", "arms", "primary_comparison", "secondary_comparison",
    "fixed_signal", "comparison_split", "data_dir",
)


class SettingsError(ValueError):
    """The settings ask for something this code does not run."""


def load_settings(path: Path) -> Dict[str, Any]:
    s = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in s]
    if missing:
        raise SettingsError(f"settings are missing {missing}")
    if s["epsilon_scale"] != {"unit": LUNAR_LANDER_EPSILON_UNIT, "payoff_floor": LUNAR_LANDER_PAYOFF_FLOOR}:
        raise SettingsError("epsilon_scale must be the LunarLander scale")
    if s["risk"] != "task":
        raise SettingsError('only the task-danger risk is implemented: "task"')
    if set(s["seeds"]) != set(SPLITS):
        raise SettingsError(f"seeds must name exactly {SPLITS}")
    ranges = {split: split_seeds(s, split) for split in SPLITS}
    for a in SPLITS:
        for b in SPLITS:
            if a < b and set(ranges[a]) & set(ranges[b]):
                raise SettingsError(f"the {a} and {b} starts overlap")
    offset = s["held_out_execution_offset"]
    flights = {split: {x + offset for x in ranges[split]} for split in SPLITS}
    for a in SPLITS:
        for b in SPLITS:
            if a != b and flights[a] & set(ranges[b]):
                raise SettingsError(f"the {a} held-out starts overlap the {b} starts")
    length = s["sequence_length"]
    if any(len(ranges[split]) % length for split in SPLITS):
        raise SettingsError(f"every split must hold whole sequences of {length} starts")
    if set(s["regimes"]) != set(REGIMES):
        raise SettingsError(f"regimes must be exactly {REGIMES}")
    unknown = [a for a in s["arms"] if a not in ARMS]
    if unknown:
        raise SettingsError(f"unknown arms {unknown}")
    for key in ("primary_comparison", "secondary_comparison"):
        if not set(s[key]) <= set(s["arms"]):
            raise SettingsError(f"{key} names an arm that is not run")
    if s["comparison_split"] not in ("validation", "final"):
        raise SettingsError('comparison_split must be "validation" or "final"')
    return s


def settings_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_seeds(settings: Dict[str, Any], split: str) -> List[int]:
    first, last = settings["seeds"][split]
    return list(range(int(first), int(last) + 1))


def sequences(settings: Dict[str, Any], split: str) -> List[List[int]]:
    seeds = split_seeds(settings, split)
    n = int(settings["sequence_length"])
    return [seeds[i:i + n] for i in range(0, len(seeds), n)]


# --- episode caches -----------------------------------------------------------


def _build_chunk(job: tuple) -> Dict[str, Any]:
    kind, evaluation, execution = job
    import torch

    torch.set_num_threads(1)
    return EpisodeCache.build(kind, evaluation, execution).data


def build_cache(kind: str, evaluation: Sequence[int], execution: Sequence[int], workers: int) -> EpisodeCache:
    """`EpisodeCache.build`, split over worker processes and merged; the same flights."""
    evaluation = sorted(int(s) for s in evaluation)
    execution = sorted(int(s) for s in execution)
    workers = max(1, min(int(workers), len(evaluation)))
    if workers == 1:
        return EpisodeCache.build(kind, evaluation, execution)
    chunks = [evaluation[i::workers] for i in range(workers)]
    offset_of = dict(zip(evaluation, execution)) if len(execution) == len(evaluation) else None
    jobs = []
    for chunk in chunks:
        held_out = [offset_of[s] for s in chunk] if offset_of else []
        jobs.append((kind, chunk, held_out))
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_build_chunk, jobs)
    merged = dict(parts[0])
    merged["evaluations"] = {}
    merged["executions"] = {}
    for part in parts:
        if part["fingerprint"] != parts[0]["fingerprint"] or part["candidate_ids"] != parts[0]["candidate_ids"]:
            raise RuntimeError("cache chunks were built under different code or candidates")
        merged["evaluations"].update(part["evaluations"])
        merged["executions"].update(part["executions"])
    merged["evaluation_seeds"] = evaluation
    merged["execution_seeds"] = execution
    return EpisodeCache(merged)


def cache_for(settings: Dict[str, Any], split: str, *, workers: int = 6) -> tuple:
    """This split's cache: reused when it matches, otherwise flown and saved. Returns (cache, info)."""
    seeds = split_seeds(settings, split)
    offset = int(settings["held_out_execution_offset"])
    execution = [s + offset for s in seeds]
    path = REPO / settings["data_dir"] / "caches" / f"{split}.json"
    shown = str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)
    reasons = ["no saved cache"]
    if path.is_file():
        saved = EpisodeCache.load(path)
        reasons = saved.mismatches(settings["candidates"], seeds, execution)
        if not reasons:
            return saved, {"path": shown, "reused": True,
                           "fingerprint": saved.fingerprint, "built_under": saved.built_under}
    cache = build_cache(settings["candidates"], seeds, execution, workers)
    cache.save(path)
    return cache, {"path": shown, "reused": False, "rebuilt_because": reasons,
                   "fingerprint": cache.fingerprint, "built_under": cache.built_under}


# --- governors and controllers ------------------------------------------------


def make_governor(settings: Dict[str, Any], initial_goals: Optional[np.ndarray] = None) -> Any:
    scales = settings["appraisal_scales"]
    overrides = {} if initial_goals is None else {"initial_goals": np.asarray(initial_goals, dtype=np.float64)}
    return make_lunar_lander_governor(
        payoff_scale=float(scales["payoff"]),
        motive_scale=float(scales["motive"]),
        cvar_samples=int(settings["cvar_samples"]),
        **overrides,
    )


def jittered_goals(settings: Dict[str, Any], sequence_index: int, split: str) -> np.ndarray:
    """The varied-goals regime's starting goals: one draw per sequence, fixed by the settings."""
    jitter = float(settings["regimes"]["varied_goals"]["goal_jitter"])
    seed = [int(settings["regime_seed"]), SPLITS.index(split), int(sequence_index)]
    rng = np.random.default_rng(seed)
    goals = np.asarray(LUNAR_LANDER_INITIAL_GOALS, dtype=np.float64)
    return np.clip(goals + rng.uniform(-jitter, jitter, size=goals.shape), 0.0, G_MAX)


def fixed_signal(settings: Dict[str, Any]) -> GovernorSignal:
    fs = settings["fixed_signal"]
    return GovernorSignal(weights=np.asarray(fs["weights"], dtype=np.float64),
                          pds_epsilon=float(fs["epsilon"]), cvar_tail_level=float(fs["alpha"]))


def direct_controller(settings: Dict[str, Any], governor: Any) -> MetaMoController:
    """The direct mapping, built as the finished evaluation builds its adaptive arm.

    One difference: its PDS gate checks the full simplex on every call, so a
    start certified a second time is judged exactly as the first time.
    """
    from dataclasses import replace

    torch_seed = int(settings["torch_seed"])
    pipeline = lunar_demo.build_pipeline(seed=torch_seed, gates="pds",
                                         cvar_samples=int(settings["cvar_samples"]), mdn_path=None)
    pipeline.config = replace(pipeline.config, pds_over_full_simplex=True)
    return MetaMoController(governor, pipeline, seed=torch_seed, epsilon_scale=lunar_lander_epsilon_scale())


def arm_controller(arm: str, settings: Dict[str, Any], mdn: Any = None) -> MetaMoController:
    """A fresh governor, pipeline and controller for one arm."""
    if arm == "direct":
        return direct_controller(settings, make_governor(settings))
    if arm == "fixed":
        return direct_controller(settings, FakeGovernor([fixed_signal(settings)]))
    if mdn is None:
        raise ValueError(f"arm {arm!r} needs the MDN")
    import torch

    from bridge.mdn_controller import MdnConditionedController, direct_pipeline, mdn_pipeline

    torch_seed = int(settings["torch_seed"])
    torch.manual_seed(torch_seed)
    samples = int(settings["cvar_samples"])
    return MdnConditionedController(
        make_governor(settings),
        mdn_pipeline(mdn, mode=arm, cvar_samples=samples, cvar_seed=torch_seed),
        mdn=mdn,
        fallback_pipeline=direct_pipeline(mdn, cvar_samples=samples),
        seed=torch_seed,
        epsilon_scale=lunar_lander_epsilon_scale(),
    )


# --- one sequence -------------------------------------------------------------


def held_out(cache: EpisodeCache, skill_id: str, seed: int) -> Dict[str, Any]:
    """A skill's measured outcome from `seed`, as the gate would score it there."""
    delta_r, delta_n, info = cache.execute(skill_id, seed)
    baseline_payoff = float(cache.execute(NOOP_BASELINE.skill_id, seed)[2]["terminal_reward"])
    return {
        "delta_r": float(delta_r),
        "delta_n": [float(v) for v in delta_n],
        "result": lunar_demo.episode_result(info),
        "task_failure": baseline_payoff + float(delta_r) < LUNAR_LANDER_PAYOFF_FLOOR,
    }


def run_sequence(
    controller: MetaMoController,
    cache: EpisodeCache,
    seeds: Sequence[int],
    *,
    settings: Dict[str, Any],
    flight_offset: int,
    forced_noop_steps: int = 0,
    regime: str = "natural",
) -> List[Dict[str, Any]]:
    """Run one sequence; return a record per decision.

    `flight_offset` is 0 (fly from the start certified on) or the held-out
    offset. Every candidate's outcome on s + held-out offset is recorded
    either way, for the targets and the analysis.
    """
    held_out_offset = int(settings["held_out_execution_offset"])
    governor = controller.governor
    torch_seed = int(settings["torch_seed"])
    steps: List[Dict[str, Any]] = []
    for k, seed in enumerate(seeds):
        baseline_stats, records = cache.evaluate(seed)
        observation = np.asarray(baseline_stats["info"]["start_obs"])
        psi = (build_mdn_context(observation, governor)
               if hasattr(governor, "context_features") and not isinstance(governor, FakeGovernor) else None)
        metamo_signal = governor.signal()
        forced = k < forced_noop_steps
        flight_seed = int(seed) + int(flight_offset)
        flown: Dict[str, Any] = {}

        def outcome_for(selected: Any, _seed: int = flight_seed, _forced: bool = forced):
            skill_id = NOOP_BASELINE.skill_id if (_forced or selected is None) else selected.skill_id
            delta_r, delta_n, info = cache.execute(skill_id, _seed)
            flown.update(skill_id=skill_id, result=lunar_demo.episode_result(info),
                         delta_r=float(delta_r), delta_n=[float(v) for v in delta_n], steps=int(info["steps"]))
            return episode_outcome(delta_r, delta_n, info,
                                   admitted=selected is not None and not _forced, task_risk=True)

        record = controller.step(context=observation, candidate_skills=records,
                                 baseline_stats=baseline_stats, outcome_for=outcome_for, seed=torch_seed)
        scale = controller.epsilon_scale
        candidates = []
        for r in controller.last_records:
            measured = held_out(cache, r.skill_id, int(seed) + held_out_offset)
            candidates.append({
                "skill_id": r.skill_id,
                "delta_r": float(r.delta_r),
                "delta_n": [float(v) for v in r.delta_n],
                "admitted": bool(r.is_certified),
                "task_failure": bool(scale.fails_task(r, baseline_stats)),
                "gate_verdicts": (r.metadata or {}).get("gate_verdicts"),
                "admission_route": (r.metadata or {}).get("admission_route"),
                "held_out_delta_r": measured["delta_r"],
                "held_out_delta_n": measured["delta_n"],
                "held_out_result": measured["result"],
                "held_out_task_failure": measured["task_failure"],
            })
        stimulus = getattr(governor, "last_stimulus", None)
        steps.append({
            "step": k,
            "seed": int(seed),
            "flight_seed": flight_seed,
            "regime": regime,
            "forced": forced,
            "psi": None if psi is None else [float(v) for v in psi.values],
            "signal": {"weights": [float(w) for w in record.weights],
                       "epsilon": float(record.pds_epsilon), "alpha": float(record.cvar_tail_level)},
            "metamo_weights": [float(w) for w in metamo_signal.weights],
            "pds_tolerance": float(record.pds_tolerance),
            "modulators": dict(record.modulators) or None,
            "mdn": record.mdn,
            "candidates": candidates,
            "selected": record.selected_skill_id,
            "flown_skill_id": flown["skill_id"],
            "result": flown["result"],
            "flown_delta_r": flown["delta_r"],
            "flown_delta_n": flown["delta_n"],
            "flown_steps": flown["steps"],
            "feedback": None if stimulus is None else {
                "admitted": record.selected_skill_id is not None and not forced,
                "risk": float(stimulus.risk), "novelty": float(stimulus.novelty),
                "conduciveness": float(stimulus.conduciveness), "effort": float(stimulus.effort),
            },
        })
    return steps


def feature_names(settings: Dict[str, Any]) -> tuple:
    """psi's names for this setup: the observation's, then the governor's."""
    from bridge.mdn_context import observation_names

    names, _ = make_governor(settings).context_features()
    return observation_names(lunar_demo.OBS_DIM) + tuple(names)


def regime_runs(settings: Dict[str, Any], split: str) -> List[Dict[str, Any]]:
    """Every (regime, sequence) the collection runs on a split, with how to set it up."""
    runs = []
    for index, seeds in enumerate(sequences(settings, split)):
        for regime in REGIMES:
            spec = settings["regimes"][regime]
            runs.append({
                "regime": regime,
                "sequence": index,
                "seeds": seeds,
                "forced_noop_steps": int(spec.get("forced_noop_steps", 0)),
                "initial_goals": jittered_goals(settings, index, split) if regime == "varied_goals" else None,
            })
    return runs


def collect_split(settings: Dict[str, Any], split: str, cache: EpisodeCache,
                  progress: Optional[Callable[[str], None]] = None) -> List[Dict[str, Any]]:
    """The collection rows of one development split: every regime over every sequence."""
    if split not in DEVELOPMENT_SPLITS:
        raise SettingsError(f"training data comes from development starts only, not {split!r}")
    offset = int(settings["held_out_execution_offset"])
    rows: List[Dict[str, Any]] = []
    for run in regime_runs(settings, split):
        governor = make_governor(settings, run["initial_goals"])
        controller = direct_controller(settings, governor)
        steps = run_sequence(controller, cache, run["seeds"], settings=settings, flight_offset=offset,
                             forced_noop_steps=run["forced_noop_steps"], regime=run["regime"])
        for step in steps:
            step["split"] = split
            step["sequence"] = run["sequence"]
            step["initial_goals"] = None if run["initial_goals"] is None else [float(g) for g in run["initial_goals"]]
        rows.extend(steps)
        if progress:
            progress(f"{split} {run['regime']} sequence {run['sequence']}")
    return rows
