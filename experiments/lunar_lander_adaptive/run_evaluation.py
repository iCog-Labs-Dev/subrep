"""Run the LunarLander evaluation: every arm, in both modes, from one settings file.

    python experiments/lunar_lander_adaptive/run_evaluation.py --settings SETTINGS.json
        [--allow-unfrozen] [--out DIR] [--arms a,b] [--modes same_seed,held_out]

The settings file is the only input. The script refuses to run unless it is
committed and unchanged (`git ls-files` and `git diff HEAD` on it), so a final
run cannot use settings that were edited after the freeze. `--allow-unfrozen`
lifts that for development runs and marks the output `"frozen": false`. The
seeds reserved for the final evaluation are refused unless the settings are
frozen.

Modes:
  same_seed   each step certifies on seed s and flies the selected skill from s
  held_out    each step certifies on seed s and flies it from s + offset, a start
              the gates never saw

Every episode comes from one cache (cache.py), flown once. Each arm starts from
a fresh governor, pipeline and controller, seeded the same way, so the arms are
paired by seed. Writes, under --out (default runs/lunar_lander_adaptive/<settings name>/):

  episodes.json            the episode cache, reused only when its candidates, seeds and
                           flight fingerprint match (cache.py); otherwise flown again
  <mode>/<arm>.json        config, every step, summary
  <mode>/<arm>.txt         the loop's printed rows
  run_info.json            settings, their hash, the commit, the git status, frozen or not,
                           the platform and package versions, and the cache: reused or
                           rebuilt (and why), and where the cache used was built
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import demo.run_lunar_lander_metamo as lunar_demo  # noqa: E402
from bridge.controller import MetaMoController  # noqa: E402
from bridge.governor import FakeGovernor  # noqa: E402
from bridge.protocol import GovernorSignal  # noqa: E402
from env.lunar_lander_metamo import (  # noqa: E402
    LUNAR_LANDER_EPSILON_UNIT,
    LUNAR_LANDER_PAYOFF_FLOOR,
    lunar_lander_epsilon_scale,
    make_lunar_lander_governor,
)
from experiments.lunar_lander_adaptive.arms import (  # noqa: E402
    ARMS,
    METAMO_ARMS,
    NoCertificationController,
    OverriddenSignal,
    RandomCertifiedController,
    policy_arm_steps,
    policy_chooser,
)
from experiments.lunar_lander_adaptive.cache import EpisodeCache  # noqa: E402
from experiments.lunar_lander_adaptive.provenance import PACKAGES, platform_info  # noqa: E402,F401

MODES = ("same_seed", "held_out")
# Reserved for the final evaluation and its held-out execution: refused unless frozen.
RESERVED_SEEDS = set(range(5000, 5050)) | set(range(15000, 15050))
REQUIRED = (
    "scoring", "epsilon_scale", "appraisal_scales", "risk", "budget_coefficients", "weight_mapping",
    "candidates", "gates", "mdn", "cvar_samples", "no_selection", "torch_seed", "fixed_signal",
    "arms", "primary_comparison", "random_arm_seed", "ppo_skill", "safety_weight_bands",
    "evaluation_seeds", "held_out_execution_offset",
)


class SettingsError(ValueError):
    """The settings ask for something this code does not run."""


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)


def freeze_state(path: Path) -> Dict[str, Any]:
    """Whether the settings file is committed and unchanged, and what it was run with."""
    path = Path(path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        relative = path.relative_to(REPO).as_posix()
    except ValueError:
        relative = None
    tracked = relative is not None and _git("ls-files", "--error-unmatch", relative).returncode == 0
    unchanged = tracked and _git("diff", "--quiet", "HEAD", "--", relative).returncode == 0
    return {
        "settings": relative or str(path),
        "settings_sha256": digest,
        "frozen": bool(tracked and unchanged),
        "commit": _git("rev-parse", "HEAD").stdout.strip(),
        "git_status": _git("status", "--porcelain").stdout.splitlines(),
    }


def load_settings(path: Path) -> Dict[str, Any]:
    """Read the settings and check they describe what this code runs."""
    s = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in s]
    if missing:
        raise SettingsError(f"settings are missing {missing}")
    if s["scoring"] != {"safety_includes_landing": True}:
        raise SettingsError("only the kept scoring convention is implemented: "
                            '{"safety_includes_landing": true}')
    if s["epsilon_scale"] != {"unit": LUNAR_LANDER_EPSILON_UNIT, "payoff_floor": LUNAR_LANDER_PAYOFF_FLOOR}:
        raise SettingsError(f"epsilon_scale must be the LunarLander scale: unit {LUNAR_LANDER_EPSILON_UNIT}, "
                            f"payoff_floor {LUNAR_LANDER_PAYOFF_FLOOR}")
    if s["budget_coefficients"] != "defaults" or s["weight_mapping"] != "lunar_lander_weights":
        raise SettingsError('budget_coefficients must be "defaults" and weight_mapping "lunar_lander_weights"')
    unknown = [a for a in s["arms"] if a not in ARMS]
    if unknown or not set(s["primary_comparison"]) <= set(s["arms"]):
        raise SettingsError(f"unknown arms {unknown}, or a primary comparison arm that is not run")
    first, last = s["evaluation_seeds"]
    if not (isinstance(first, int) and isinstance(last, int) and first <= last):
        raise SettingsError("evaluation_seeds must be [first, last] integers")
    if not (isinstance(s["held_out_execution_offset"], int) and s["held_out_execution_offset"] > 0):
        raise SettingsError("held_out_execution_offset must be a positive integer")
    return s


def evaluation_seeds(settings: Dict[str, Any]) -> List[int]:
    first, last = settings["evaluation_seeds"]
    return list(range(first, last + 1))


def demo_argv(settings: Dict[str, Any], offset: int, fixed: bool) -> List[str]:
    """The demo options this arm and mode run with; parsed by the demo's own parser."""
    seeds = evaluation_seeds(settings)
    scales = settings["appraisal_scales"]
    argv = [
        # The direct mapping: this evaluation compares MetaMo's own weights and budgets.
        "--mode", "direct",
        "--steps", str(len(seeds)), "--seed", str(seeds[0]),
        "--candidates", settings["candidates"], "--epsilon-scale", "on", "--risk", settings["risk"],
        "--appraisal-scales", f"{float(scales['payoff'])!r},{float(scales['motive'])!r}",
        "--gates", settings["gates"], "--cvar-samples", str(settings["cvar_samples"]),
        "--no-selection", settings["no_selection"], "--execute-seed-offset", str(offset),
    ]
    if settings["mdn"] is not None:
        argv += ["--mdn", str(REPO / settings["mdn"])]
    if fixed:
        fs = settings["fixed_signal"]
        argv += ["--governor", "fixed", "--weights", ",".join(repr(float(w)) for w in fs["weights"]),
                 "--epsilon", repr(float(fs["epsilon"])), "--alpha", repr(float(fs["alpha"]))]
    return argv


def fixed_signal(settings: Dict[str, Any]) -> GovernorSignal:
    fs = settings["fixed_signal"]
    return GovernorSignal(weights=np.asarray(fs["weights"], dtype=np.float64),
                          pds_epsilon=float(fs["epsilon"]), cvar_tail_level=float(fs["alpha"]))


def run_metamo_arm(arm: str, settings: Dict[str, Any], episodes: Any, offset: int) -> Dict[str, Any]:
    """One MetaMo-driven arm, through the demo's loop."""
    args = lunar_demo.parse_args(demo_argv(settings, offset, fixed=arm == "fixed"))
    torch_seed = int(settings["torch_seed"])
    scales = settings["appraisal_scales"]

    def metamo():
        return make_lunar_lander_governor(payoff_scale=float(scales["payoff"]),
                                          motive_scale=float(scales["motive"]),
                                          cvar_samples=args.cvar_samples)

    if arm == "fixed":
        governor: Any = FakeGovernor([args.fixed_signal])
    elif arm == "adaptive_weights_fixed_budgets":
        governor = OverriddenSignal(metamo(), fixed_signal(settings), keep="weights")
    elif arm == "fixed_weights_adaptive_budgets":
        governor = OverriddenSignal(metamo(), fixed_signal(settings), keep="budgets")
    else:
        governor = metamo()
    pipeline = lunar_demo.build_pipeline(seed=torch_seed, gates=args.gates,
                                         cvar_samples=args.cvar_samples, mdn_path=args.mdn)
    scale = lunar_lander_epsilon_scale()
    if arm == "random_certified":
        controller: MetaMoController = RandomCertifiedController(
            governor, pipeline, seed=torch_seed, epsilon_scale=scale,
            random_seed=int(settings["random_arm_seed"]))
    elif arm == "no_certification":
        controller = NoCertificationController(governor, pipeline, seed=torch_seed, epsilon_scale=scale)
    else:
        controller = MetaMoController(governor, pipeline, seed=torch_seed, epsilon_scale=scale)

    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        steps = lunar_demo.run_loop(args, episodes, controller, torch_seed=torch_seed)
    if arm == "no_certification":
        for step, verdicts in zip(steps, controller.gate_verdicts):
            for c in step["candidates"]:
                c["gate_verdict"] = verdicts[c["skill_id"]]
    summary = lunar_demo.summarise(steps, scale)
    has_modulators = hasattr(governor, "modulator_summary")
    summary["final_modulators"] = (
        {k: float(v) for k, v in governor.modulator_summary().items()} if has_modulators else None
    )
    return {"steps": steps, "summary": summary, "printed": printed.getvalue(),
            "argv": recorded_argv(settings, offset, arm)}


def recorded_argv(settings: Dict[str, Any], offset: int, arm: str) -> List[str]:
    """The demo options as recorded: paths relative to the repository, so runs compare across machines."""
    prefix = str(REPO) + "/"
    return [a[len(prefix):] if a.startswith(prefix) else a
            for a in demo_argv(settings, offset, fixed=arm == "fixed")]


def run_policy_arm(arm: str, settings: Dict[str, Any], cache: EpisodeCache, offset: int) -> Dict[str, Any]:
    choose = policy_chooser(arm, cache.data["candidate_ids"], int(settings["random_arm_seed"]),
                            settings["ppo_skill"])
    steps = policy_arm_steps(cache, evaluation_seeds(settings), offset, choose, lunar_demo.episode_result)
    summary = {
        "selections": dict(sorted(Counter(s["selected"] for s in steps).items())),
        "results": dict(sorted(Counter(s["result"] for s in steps).items())),
    }
    return {"steps": steps, "summary": summary, "printed": "", "argv": None}


def episode_cache(settings: Dict[str, Any], path: Path) -> Tuple[EpisodeCache, Dict[str, Any]]:
    """The cache for this run, and how it was obtained.

    A saved cache is reused only when its candidates, seeds and flight
    fingerprint all match (`EpisodeCache.mismatches`). Otherwise the episodes
    are flown again and the cache is replaced, and the reasons are recorded.
    Either way the record keeps where the cache that was used was built, so a
    reused cache is not credited to this run's commit or platform.
    """
    seeds = evaluation_seeds(settings)
    offset = settings["held_out_execution_offset"]
    execution = [s + offset for s in seeds]
    reasons: List[str] = ["no saved cache"]
    if path.is_file():
        try:
            saved = EpisodeCache.load(path)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            reasons = [f"unreadable cache: {error}"]
        else:
            reasons = saved.mismatches(settings["candidates"], seeds, execution)
            if not reasons:
                return saved, {"reused": True, "rebuilt_because": [], "built_under": saved.built_under,
                               "fingerprint": saved.fingerprint}
    cache = EpisodeCache.build(settings["candidates"], seeds, execution)
    cache.save(path)
    return cache, {"reused": False, "rebuilt_because": reasons, "built_under": cache.built_under,
                   "fingerprint": cache.fingerprint}


def run(settings_path: Path, *, allow_unfrozen: bool = False, out: Optional[Path] = None,
        arms: Optional[Sequence[str]] = None, modes: Sequence[str] = MODES) -> Dict[str, Any]:
    state = freeze_state(settings_path)
    settings = load_settings(settings_path)
    if not state["frozen"] and not allow_unfrozen:
        raise SettingsError(f"{state['settings']} is not committed and unchanged; commit it, "
                            "or pass --allow-unfrozen for a development run")
    seeds = evaluation_seeds(settings)
    offset = settings["held_out_execution_offset"]
    touched = set(seeds) | {s + offset for s in seeds}
    if touched & RESERVED_SEEDS and not state["frozen"]:
        raise SettingsError("the reserved evaluation seeds need frozen settings")
    arms = list(settings["arms"] if arms is None else arms)
    unknown = [a for a in arms if a not in settings["arms"]]
    if unknown:
        raise SettingsError(f"arms {unknown} are not in the settings")

    out = Path(out) if out is not None else REPO / "runs" / "lunar_lander_adaptive" / Path(settings_path).stem
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    cache, cache_info = episode_cache(settings, out / "episodes.json")
    for mode in modes:
        mode_offset = 0 if mode == "same_seed" else offset
        (out / mode).mkdir(exist_ok=True)
        for arm in arms:
            result = (run_metamo_arm(arm, settings, cache, mode_offset) if arm in METAMO_ARMS
                      else run_policy_arm(arm, settings, cache, mode_offset))
            record = {"arm": arm, "mode": mode, "settings_sha256": state["settings_sha256"],
                      "frozen": state["frozen"], "demo_argv": result["argv"],
                      "steps": result["steps"], "summary": result["summary"]}
            (out / mode / f"{arm}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
            (out / mode / f"{arm}.txt").write_text(result["printed"], encoding="utf-8")
    info = {**state, "settings_content": settings, "metamo_commit": lunar_demo.metamo_commit(),
            "platform": platform_info(), "cache": cache_info,
            "arms": arms, "modes": list(modes), "evaluation_seeds": seeds,
            "execution_seeds": [s + offset for s in seeds], "runtime_seconds": round(time.time() - start, 1)}
    (out / "run_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--allow-unfrozen", action="store_true",
                        help="run settings that are not committed and unchanged (development only)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--arms", default=None, help="comma-separated subset of the settings' arms")
    parser.add_argument("--modes", default=",".join(MODES), help="comma-separated: same_seed, held_out")
    args = parser.parse_args(argv)
    modes = [m for m in args.modes.split(",") if m]
    if any(m not in MODES for m in modes):
        parser.error(f"--modes must be from {MODES}")
    try:
        info = run(args.settings, allow_unfrozen=args.allow_unfrozen, out=args.out,
                   arms=None if args.arms is None else [a for a in args.arms.split(",") if a],
                   modes=modes)
    except SettingsError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"frozen: {info['frozen']}   settings sha256: {info['settings_sha256'][:12]}   "
          f"commit: {info['commit'][:10]}   runtime: {info['runtime_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
