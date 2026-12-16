"""Compare the direct MetaMo mapping with the MDN mode over independent sequences.

    python -m experiments.lunar_lander_mdn.run_comparison --settings SETTINGS.json
        [--allow-unfrozen] [--out DIR] [--arms a,b] [--modes held_out,same_seed] [--workers 6]

Each arm runs every sequence of the settings' comparison split (validation for
development, final for the frozen run), each with a fresh governor, pipeline
and controller, so sequences are independent and feedback carries over only
within one. Arms are paired by sequence: the same starts in the same order.

  direct            MetaMo's weights; guard + full-simplex PDS (the default)
  mdn               the MDN mean; guard + (PDS over the MDN region, or CVaR)
  mdn_full_simplex  the MDN mean; guard + (full-simplex PDS, or CVaR)
  mdn_selection     the MDN mean; guard + full-simplex PDS
  fixed             MetaMo's starting signal held fixed

Modes: held_out (certify on s, fly from s + offset; primary) and same_seed.
Nothing is forced: every flight is the skill SubRep selected, or the noop when
it abstains.

The settings file must be committed and unchanged (as in the finished
evaluation) unless --allow-unfrozen; the final starts are refused unless it is.
The checkpoint must match the settings' `checkpoint_sha256` when one is set.
Writes `<out>/<mode>/<arm>.json` and `run_info.json`, by default under
runs/lunar_lander_mdn/<settings name>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import demo.run_lunar_lander_metamo as lunar_demo  # noqa: E402
from bridge.mdn_priorities import ContextualMdnPriorities  # noqa: E402
from experiments.lunar_lander_adaptive.provenance import platform_info  # noqa: E402
from experiments.lunar_lander_adaptive.run_evaluation import freeze_state  # noqa: E402
from experiments.lunar_lander_mdn import loop  # noqa: E402

MODES = ("held_out", "same_seed")
MDN_ARMS = ("mdn", "mdn_full_simplex", "mdn_selection")


def load_checkpoint(settings: Dict[str, Any]) -> tuple:
    path = REPO / settings["checkpoint"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = settings.get("checkpoint_sha256")
    if expected is not None and expected != digest:
        raise loop.SettingsError(f"{settings['checkpoint']} has sha256 {digest}, not the frozen {expected}")
    model = ContextualMdnPriorities.load(path, ("Safety", "Fuel"), feature_names=loop.feature_names(settings))
    return model, digest


def run_arm(arm: str, settings: Dict[str, Any], cache: Any, model: Any, offset: int) -> List[Dict[str, Any]]:
    steps: List[Dict[str, Any]] = []
    for index, seeds in enumerate(loop.sequences(settings, settings["comparison_split"])):
        controller = loop.arm_controller(arm, settings, model if arm in MDN_ARMS else None)
        for step in loop.run_sequence(controller, cache, seeds, settings=settings, flight_offset=offset):
            step["sequence"] = index
            steps.append(step)
    return steps


def run(settings_path: Path, *, allow_unfrozen: bool = False, out: Optional[Path] = None,
        arms: Optional[Sequence[str]] = None, modes: Sequence[str] = MODES, workers: int = 6) -> Dict[str, Any]:
    state = freeze_state(settings_path)
    settings = loop.load_settings(settings_path)
    if not state["frozen"] and not allow_unfrozen:
        raise loop.SettingsError(f"{state['settings']} is not committed and unchanged; commit it, "
                                 "or pass --allow-unfrozen for a development run")
    split = settings["comparison_split"]
    if split == "final" and not state["frozen"]:
        raise loop.SettingsError("the final starts need frozen settings")
    arms = list(settings["arms"] if arms is None else arms)
    unknown = [a for a in arms if a not in settings["arms"]]
    if unknown:
        raise loop.SettingsError(f"arms {unknown} are not in the settings")

    model, digest = load_checkpoint(settings)
    out = Path(out) if out is not None else REPO / "runs" / "lunar_lander_mdn" / Path(settings_path).stem
    start = time.time()
    cache, cache_info = loop.cache_for(settings, split, workers=workers)
    for mode in modes:
        offset = int(settings["held_out_execution_offset"]) if mode == "held_out" else 0
        (out / mode).mkdir(parents=True, exist_ok=True)
        for arm in arms:
            steps = run_arm(arm, settings, cache, model, offset)
            record = {"arm": arm, "mode": mode, "settings_sha256": state["settings_sha256"],
                      "frozen": state["frozen"], "split": split, "steps": steps}
            (out / mode / f"{arm}.json").write_text(json.dumps(record), encoding="utf-8")
            print(f"{mode:<9} {arm:<17} {len(steps)} decisions", flush=True)
    info = {**state, "settings_content": settings, "checkpoint": settings["checkpoint"],
            "checkpoint_sha256": digest, "checkpoint_metadata": {
                k: model.metadata.get(k) for k in ("lambda", "kappa", "settings_sha256", "metamo_commit")},
            "metamo_commit": lunar_demo.metamo_commit(), "platform": platform_info(), "cache": cache_info,
            "arms": arms, "modes": list(modes), "split": split,
            "sequences": loop.sequences(settings, split), "runtime_seconds": round(time.time() - start, 1)}
    (out / "run_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--allow-unfrozen", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--arms", default=None)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    modes = [m for m in args.modes.split(",") if m]
    if any(m not in MODES for m in modes):
        parser.error(f"--modes must be from {MODES}")
    try:
        info = run(args.settings, allow_unfrozen=args.allow_unfrozen, out=args.out,
                   arms=None if args.arms is None else [a for a in args.arms.split(",") if a],
                   modes=modes, workers=args.workers)
    except loop.SettingsError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"frozen: {info['frozen']}   split: {info['split']}   runtime: {info['runtime_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
