"""
Run village nights on the real Minecraft server and certify every decision.

Each night restores the dusk_v2 snapshot on the server. At every decision SubRep
certifies the options with paired rollouts in the simulator, started from the
real state the bot observed (the paper's "State Graph as simulator"), and the
bot then runs the chosen option on the server. Weights come from the MDN over
its weight region (the subrep_mdn policy of demo/run_village_night.py).

A night's files are written as soon as it ends, and nights already in the
report directory are skipped, so an interrupted run resumes where it stopped.
A failed night raises and leaves no files.

Usage (in WSL, with the server and bot set up; see minecraft/bot/README.md):
    python -m demo.run_village_real_nights [--nights N] [--first-seed S] [--model-seeds K]
                                           [--mdn-checkpoint PATH] [--snapshot-id ID]
                                           [--report-dir PATH]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from demo.run_village_night import (
    DEFAULT_MDN_CHECKPOINT,
    _timeline_markdown,
    _ungated_choice,
    _write_night_artifacts,
)
from village_sim.night import NightResult, NightRunner
from village_sim.options import PROTECTED_WAIT
from village_sim.weights import load_weight_model

DEFAULT_REPORT_DIR = Path("demo/artifacts/village_real")
DEFAULT_SNAPSHOT_ID = "dusk_v2"
DEFAULT_NIGHTS = 5


class _ResetRecorder:
    """Pass-through world that keeps what the last reset reported.

    The real reset reports the world digest, world seed and run id, which
    ``NightRunner.run`` does not return; they are what makes a real night
    traceable, since the server itself cannot be seeded.
    """

    def __init__(self, env) -> None:
        self.env = env
        self.reset_info: dict | None = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, seed=None, options=None):
        state, info = self.env.reset(seed=seed, options=options)
        self.reset_info = dict(info)
        return state, info

    def step(self, action):
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()


def _minecraft_world(snapshot_id: str):
    # Imported here because the server code needs a POSIX system (fcntl).
    from env.minecraft.adapter import MinecraftVillageEnv

    return MinecraftVillageEnv(snapshot_id=snapshot_id)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _night_record(night: NightResult, reset_info: dict, wall_seconds: float, settings: dict) -> dict:
    chosen = Counter(d.chosen for d in night.decisions if d.chosen != PROTECTED_WAIT.option_id)
    return {
        **settings,
        "seed": night.seed,
        "run_id": reset_info["run_id"],
        "reset_digest": reset_info["digest"],
        "world_seed": reset_info["seed"],
        "task_status": night.task_status,
        "casualties": night.casualties,
        "raid_outcome": night.final_state.raid_outcome,
        "final_reputation": night.final_state.reputation,
        "final_world_tick": night.final_state.world_tick,
        "decisions": len(night.decisions),
        "gate_changed_decisions": sum(d.chosen != _ungated_choice(d) for d in night.decisions),
        "steps": sum(d.steps for d in night.decisions),
        "options_run": dict(sorted(chosen.items())),
        "certificates": len(night.certificates),
        "wall_seconds": round(wall_seconds, 1),
        # Kept with the record so a resumed run can still report every night's timeline.
        "timeline_markdown": _timeline_markdown(night),
    }


def run_real_nights(
    nights: int = DEFAULT_NIGHTS,
    report_dir: Path | None = None,
    *,
    first_seed: int = 0,
    model_seeds: int = 30,
    mdn_checkpoint: Path | None = DEFAULT_MDN_CHECKPOINT,
    snapshot_id: str = DEFAULT_SNAPSHOT_ID,
    make_world: Callable[[str], object] = _minecraft_world,
    verbose: bool = True,
) -> dict:
    """Run and certify ``nights`` real nights, seeds ``first_seed`` onwards, and write the report."""
    if nights < 1:
        raise ValueError(f"nights must be at least 1, got {nights}")
    if first_seed < 0:
        raise ValueError(f"first_seed must be non-negative, got {first_seed}")
    report_dir = Path(report_dir or DEFAULT_REPORT_DIR)
    report_dir.mkdir(parents=True, exist_ok=True)
    mdn_weights, mdn_fallback = load_weight_model(mdn_checkpoint)
    if mdn_fallback:
        # A real night costs half an hour of server time; never spend it on the wrong policy.
        raise ValueError(f"the MDN checkpoint {mdn_checkpoint} cannot be used: {mdn_fallback}")
    runner = NightRunner(model_seeds=model_seeds, gated=True, weight_model=mdn_weights)
    # Every night in one report must be certified the same way, so a resumed run checks these.
    settings = {"model_seeds": model_seeds, "mdn_checkpoint": str(mdn_checkpoint), "snapshot_id": snapshot_id}

    records = []
    for seed in range(first_seed, first_seed + nights):
        name = f"real_{seed}"
        record_path = report_dir / f"run_{name}.json"
        if record_path.exists():
            record = json.loads(record_path.read_text(encoding="utf-8"))
            recorded = {key: record.get(key) for key in settings}
            if recorded != settings:
                raise ValueError(f"night {seed} in {report_dir} was run with {recorded}, not {settings}; "
                                 "use another report directory")
            records.append(record)
            if verbose:
                print(f"night {seed}: already done, skipped")
            continue
        _seed_everything(seed)
        world = _ResetRecorder(make_world(snapshot_id))
        started = time.monotonic()
        try:
            night = runner.run(seed, world=world, reset_options={"snapshot_id": snapshot_id})
        finally:
            world.close()
        if world.reset_info["snapshot_id"] != snapshot_id:
            raise ValueError(f"the world restored {world.reset_info['snapshot_id']!r}, not {snapshot_id!r}")
        record = _night_record(night, world.reset_info, time.monotonic() - started, settings)
        _write_night_artifacts(night, report_dir, name)
        # Written last: its presence marks the night as complete.
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        records.append(record)
        if verbose:
            print(f"night {seed}: {record['task_status']}, {record['casualties']} casualties, "
                  f"{record['decisions']} decisions, {record['wall_seconds']} s")

    report = {"nights": records, **settings}
    markdown = [
        "# Real village night report", "",
        f"{len(records)} nights on the real server from the {snapshot_id} snapshot; "
        f"{model_seeds} paired simulator rollouts per option at each decision; MDN weights.", "",
        "| Seed | Run | Outcome | Casualties | Raid | Reputation | Decisions | Gate changed | Steps | Minutes |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        markdown.append(f"| {r['seed']} | {r['run_id']} | {r['task_status']} | {r['casualties']} "
                        f"| {r['raid_outcome']} | {r['final_reputation']:.2f} | {r['decisions']} "
                        f"| {r['gate_changed_decisions']} | {r['steps']} | {r['wall_seconds'] / 60:.1f} |")
    markdown.append("")
    for r in records:
        markdown += [f"### Night {r['seed']}", ""] + r["timeline_markdown"] + [""]
    report_json = report_dir / "real_night_report.json"
    report_md = report_dir / "real_night_report.md"
    report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_md.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    if verbose:
        print(f"report: {report_md}")
    return {"report": report, "report_json": report_json, "report_md": report_md, "report_dir": report_dir}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nights", type=int, default=DEFAULT_NIGHTS)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--model-seeds", type=int, default=30)
    parser.add_argument("--mdn-checkpoint", type=Path, default=DEFAULT_MDN_CHECKPOINT)
    parser.add_argument("--snapshot-id", default=DEFAULT_SNAPSHOT_ID)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()
    run_real_nights(nights=args.nights, report_dir=args.report_dir, first_seed=args.first_seed,
                    model_seeds=args.model_seeds, mdn_checkpoint=args.mdn_checkpoint,
                    snapshot_id=args.snapshot_id)
