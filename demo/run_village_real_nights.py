"""
Run village nights on the real Minecraft server and certify every decision.

Each night restores the dusk_v2 snapshot on the server. At every decision SubRep
certifies the options with paired rollouts in the simulator, started from the
real state the bot observed (the paper's "State Graph as simulator"), and the
bot then runs the chosen option on the server. Weights come from the MDN over
its weight region (the subrep_mdn policy of demo/run_village_night.py).
Each choice is printed as it is made, before the bot acts on it: the weights,
the options each gate passed or refused, and the pick; once the option has
run, its effect is printed under it (steps, events and the motives it moved).
With SUBREP_LIVE_DECISIONS set, the same facts are appended to that file, one
JSON line each, for the bot's sidebar; the file is cleared as each night starts.

A night's files are written as soon as it ends, and nights already in the
report directory are skipped, so an interrupted run resumes where it stopped.
A failed night raises and leaves no files.

With --weight-store, the MDN's weight region W_x of each situation only grows
across nights (the element-wise maximum of every region served so far), as
--weight-store does for demo/run_village_night.py. The store is saved after
each completed night, so an interrupted run keeps the growth of the nights it
finished, and each night records the store's sha256 from before and after it
ran. A resumed run refuses a store that changed since the last finished night.

With --gaps-only it runs nothing on the server. It replays every logged real
step in the simulator, from the same observed state, and reports where the
two differ: per action (ticks, state changes, refusals) and per option
(steps taken against the steps the rollouts predicted). No simulator
parameter is changed.

Usage (in WSL, with the server and bot set up; see minecraft/bot/README.md):
    python -m demo.run_village_real_nights [--nights N] [--first-seed S] [--model-seeds K]
                                           [--mdn-checkpoint PATH] [--snapshot-id ID]
                                           [--report-dir PATH] [--weight-store PATH]
    python -m demo.run_village_real_nights --gaps-only [--gap-sim-seeds K] [--logs-dir PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter, defaultdict
from dataclasses import fields
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from demo.run_village_night import (
    DEFAULT_MDN_CHECKPOINT,
    REGIONAL_NOTE,
    _timeline_markdown,
    _ungated_choice,
    _write_night_artifacts,
    weights_over,
)
from utils.weight_set_store import WeightSetStore
from village_sim.env import VillageEnv
from village_sim.mission import VillageMission
from village_sim.motives import MOTIVE_NAMES
from village_sim.night import Choice, Decision, NightResult, NightRunner
from village_sim.options import PROTECTED_WAIT
from village_sim.state import VillageState
from village_sim.weights import load_weight_model

REPO_ROOT = Path(__file__).resolve().parents[1]
# Names the file each choice and its effect are appended to, for the bot's sidebar (minecraft/bot/README.md).
LIVE_DECISIONS_ENV = "SUBREP_LIVE_DECISIONS"

DEFAULT_REPORT_DIR = Path("demo/artifacts/village_real")
DEFAULT_LOGS_DIR = Path("minecraft/logs")
DEFAULT_SNAPSHOT_ID = "dusk_v2"
DEFAULT_NIGHTS = 5
# Simulator replays per real step, as many as the paired rollouts per option.
GAP_SIM_SEEDS = 30
# State fields whose change per step is compared between the server and the simulator.
GAP_FIELDS = (
    "book_price", "reputation", "emeralds", "books", "cure_ticks_left", "cured_villagers",
    "zombie_villagers", "golem_progress", "golems", "lit_fraction", "wall_fraction",
    "route_progress", "player_health", "player_food", "hostiles", "raiders", "arrows",
)
_STATE_FIELDS = frozenset(f.name for f in fields(VillageState))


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
        "player_alive": night.final_state.player_health > 0.0,
        "raid_outcome": night.final_state.raid_outcome,
        "final_reputation": night.final_state.reputation,
        "final_world_tick": night.final_state.world_tick,
        "decisions": len(night.decisions),
        "gate_changed_decisions": sum(d.chosen != _ungated_choice(d) for d in night.decisions),
        "steps": sum(d.steps for d in night.decisions),
        "options_run": dict(sorted(chosen.items())),
        "certificates": len(night.certificates),
        "regional_certificates": sum(c.weight_region_type == "MDN_WX" for c in night.certificates),
        "wall_seconds": round(wall_seconds, 1),
        # Kept with the record so a resumed run can still report every night's timeline.
        "timeline_markdown": _timeline_markdown(night),
    }


def _regional_cell(record: dict) -> str:
    """Regional over all certificates; nights recorded before the count existed show a dash."""
    if "regional_certificates" not in record:
        return "-"
    return f"{record['regional_certificates']}/{record['certificates']}"


def choice_lines(choice: Choice) -> list[str]:
    """A choice as a few terminal lines, shown beside the 3D view while the bot acts on it."""
    def name(option_id: str) -> str:
        return option_id.removesuffix("_v1")

    passed = [a for a in choice.assessments if a.gate]
    refused = [a for a in choice.assessments if not a.gate]
    weights = " · ".join(f"{motive} {w:.2f}" for motive, w in zip(MOTIVE_NAMES, choice.weights))
    if choice.chosen == PROTECTED_WAIT.option_id:
        chosen = f"{name(choice.chosen)} (no certified skill beats waiting)"
    else:
        gate = next(a.gate for a in passed if a.option_id == choice.chosen)
        chosen = f"{name(choice.chosen)} ({gate} over {weights_over(choice.support_values)}, score {choice.score:+.3f})"
    return [
        f"decision {choice.index} · tick {choice.world_tick} · {choice.partition}",
        f"  weights  {weights}",
        "  passed   " + (" · ".join(f"{name(a.option_id)} {a.gate} {a.score:+.3f}" for a in passed) or "none"),
        "  refused  " + (" · ".join(f"{name(a.option_id)} {a.score:+.3f}" for a in refused) or "none"),
        f"  chosen   {chosen}",
    ]


# One plain-language line per skill for the sidebar, read from each option's behaviour in
# village_sim/options.py; every option must have one (tested), so a new skill cannot go unexplained.
SKILL_SUMMARIES = {
    "protected_wait_v1": "The safe baseline: wait where it is, eat if hungry, and step back into the hall from the perimeter.",
    "torch_corridor_v1": "Go to the perimeter and place up to 4 torches, crafting more if needed.",
    "iron_golem_spawn_v1": "Build an iron golem to guard the village.",
    "swing_gate_barricade_v1": "Go to the perimeter and close up to 2 gaps in the wall with gates.",
    "discount_chain_v1": "Start curing the zombie villager, for cheaper books once it converts.",
    "reputation_first_v1": "Make 2 cheap trades to raise reputation, then buy the books.",
    "buy_books_v1": "Buy the books from the librarians in the hall.",
    "archer_kite_v1": "Go to the perimeter and shoot hostiles until none are left or the arrows run out.",
    "trade_menu_hotkeys_v1": "Set up fast trading for the book purchases.",
    "safe_sprint_path_follow_v1": "Carry the books along the road to the settlement and deliver them.",
    "return_to_village_v1": "Walk back from the settlement road to the village hall.",
    "golem_then_torches_v1": "Build an iron golem, then place torches on the perimeter.",
    "gate_then_archer_v1": "Close gaps in the wall with gates, then shoot hostiles.",
}


def event_summary(events) -> list[str]:
    """Events in the order they first happened, a repeated one counted once (``light_level_increased x4``)."""
    counts = Counter(events)
    return [event if counts[event] == 1 else f"{event} x{counts[event]}" for event in dict.fromkeys(events)]


def motive_changes(decision: Decision) -> dict[str, float]:
    """The motives a decision's option moved, rounded as shown; unchanged ones are left out."""
    changes = {motive: round(after - before, 3)
               for motive, before, after in zip(MOTIVE_NAMES, decision.phi_before, decision.phi_after)}
    return {motive: change for motive, change in changes.items() if change != 0.0}


def effect_line(decision: Decision) -> str:
    """What a decision's option did once it ran, as the terminal line under its choice."""
    parts = [f"{decision.steps} steps", ", ".join(event_summary(decision.events)) or "no events"]
    changes = motive_changes(decision)
    parts.append(" · ".join(f"{motive} {change:+.3f}" for motive, change in changes.items()) or "no motive change")
    return "  effect   " + " · ".join(parts)


def state_record(state: VillageState) -> dict:
    """The world state the sidebar shows, as plain JSON types (the real adapter may hold numpy values)."""
    return {
        "tick": int(state.world_tick),
        "location": str(state.location),
        "player_health": float(state.player_health),
        "player_food": float(state.player_food),
        "armor": float(state.armor),
        "villagers_alive": int(sum(health > 0.0 for health in state.villager_health)),
        "hostiles": int(state.hostiles),
        "raid_active": bool(state.raid_active),
        "raiders": int(state.raiders),
        "golems": int(state.golems),
        "lit_fraction": float(state.lit_fraction),
        "wall_fraction": float(state.wall_fraction),
        "books": int(state.books),
        "books_delivered": int(state.books_delivered),
        "emeralds": int(state.emeralds),
        "reputation": float(state.reputation),
        "task_status": str(state.task_status),
    }


def choice_record(choice: Choice, night: int, state: VillageState) -> dict:
    """A choice and the state it was made in, as one line of the live decisions file.

    It carries the same facts as ``choice_lines``, plus the state and the
    chosen skill's summary, for the sidebar.
    """
    def name(option_id: str) -> str:
        return option_id.removesuffix("_v1")

    waited = choice.chosen == PROTECTED_WAIT.option_id
    return {
        "type": "choice",
        "night": night,
        "index": choice.index,
        "tick": choice.world_tick,
        "phase": choice.partition,
        "weights": dict(zip(MOTIVE_NAMES, choice.weights)),
        "passed": [{"name": name(a.option_id), "gate": a.gate, "score": a.score}
                   for a in choice.assessments if a.gate],
        "refused": [{"name": name(a.option_id), "score": a.score}
                    for a in choice.assessments if not a.gate],
        "chosen": name(choice.chosen),
        "chosen_summary": SKILL_SUMMARIES[choice.chosen],
        "chosen_gate": None if waited else next(a.gate for a in choice.assessments if a.option_id == choice.chosen),
        "chosen_score": None if waited else choice.score,
        "over": weights_over(choice.support_values),
        "state": state_record(state),
    }


def effect_record(decision: Decision, night: int, state: VillageState) -> dict:
    """A decision's effect and the state it left, as one line of the live decisions file."""
    return {"type": "effect", "night": night, "index": decision.index,
            "effect": {"steps": decision.steps, "events": event_summary(decision.events),
                       "motive_changes": motive_changes(decision)},
            "state": state_record(state)}


def night_start_record(night: int, snapshot_id: str, mission: VillageMission) -> dict:
    """The live file's first line of a night, written before the world is restored."""
    return {"type": "night_start", "night": night, "snapshot_id": snapshot_id,
            "mission": {"books_required": mission.books_required,
                        "protected_villagers": mission.protected_villagers,
                        "dusk_tick": mission.dusk_tick, "sunrise_tick": mission.sunrise_tick}}


def night_end_record(record: dict) -> dict:
    """The live file's last line of a night: its outcome, as the terminal's night line gives it."""
    return {"type": "night_end", "night": record["seed"], "task_status": record["task_status"],
            "casualties": record["casualties"], "decisions": record["decisions"],
            "wall_seconds": record["wall_seconds"]}


def live_decisions_path() -> Path | None:
    """The live decisions file the bot's sidebar shows, if ``SUBREP_LIVE_DECISIONS`` names one.

    A relative path is taken from the repository root, as the bot takes it, so
    the runner and the bot read the same file whichever folder each started in.
    """
    value = os.environ.get(LIVE_DECISIONS_ENV)
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _append_live(path: Path, record: dict) -> None:
    # allow_nan=False: the sidebar cannot parse NaN, so a non-finite value fails here, not silently there.
    with path.open("a", encoding="utf-8") as live:
        live.write(json.dumps(record, allow_nan=False) + "\n")


def _night_callbacks(night: int, verbose: bool, live: Path | None, world, snapshot_id: str,
                     mission: VillageMission):
    """The on_choice and on_decision callbacks of one night: the terminal lines and the live file.

    The state each line carries is read from ``world``: at a choice it is the
    state the choice was made in, and after a decision the state its option left.
    """
    if live is not None:
        # Cleared at each night's start, so the sidebar shows this night only.
        live.parent.mkdir(parents=True, exist_ok=True)
        live.write_text("", encoding="utf-8")
        _append_live(live, night_start_record(night, snapshot_id, mission))

    def on_choice(choice: Choice) -> None:
        if verbose:
            _print_choice(choice)
        if live is not None:
            _append_live(live, choice_record(choice, night, world.state))

    def on_decision(decision: Decision) -> None:
        if verbose:
            print(effect_line(decision), flush=True)
        if live is not None:
            _append_live(live, effect_record(decision, night, world.state))

    if not verbose and live is None:
        return None, None
    return on_choice, on_decision


def _print_choice(choice: Choice) -> None:
    print("\n".join(choice_lines(choice)), flush=True)


def run_real_nights(
    nights: int = DEFAULT_NIGHTS,
    report_dir: Path | None = None,
    *,
    first_seed: int = 0,
    model_seeds: int = 30,
    mdn_checkpoint: Path | None = DEFAULT_MDN_CHECKPOINT,
    snapshot_id: str = DEFAULT_SNAPSHOT_ID,
    make_world: Callable[[str], object] = _minecraft_world,
    weight_store: Path | None = None,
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
    store = None
    if weight_store is not None:
        weight_store = Path(weight_store)
        store = (WeightSetStore.load(weight_store) if weight_store.exists()
                 else WeightSetStore(num_objectives=len(MOTIVE_NAMES)))
    runner = NightRunner(model_seeds=model_seeds, gated=True, weight_model=mdn_weights, weight_store=store)
    # Every night in one report must be certified the same way, so a resumed run checks these.
    settings = {"model_seeds": model_seeds, "mdn_checkpoint": str(mdn_checkpoint), "snapshot_id": snapshot_id,
                "weight_store": None if weight_store is None else str(weight_store)}

    live = live_decisions_path()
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
        store_sha256 = (hashlib.sha256(weight_store.read_bytes()).hexdigest()
                        if weight_store is not None and weight_store.exists() else None)
        # A store edited, or saved by a night that never finished, since the last
        # finished night would start this one from a region no finished night left.
        # Records written before the after-hash existed carry none to compare.
        left = records[-1].get("weight_store_sha256_after") if records else None
        if left is not None and store_sha256 != left:
            raise ValueError(f"the weight store {weight_store} changed since night {records[-1]['seed']} finished; "
                             "restore it or use another report directory")
        world = _ResetRecorder(make_world(snapshot_id))
        on_choice, on_decision = _night_callbacks(seed, verbose, live, world, snapshot_id,
                                                  runner.model.mission)
        started = time.monotonic()
        try:
            night = runner.run(seed, world=world, reset_options={"snapshot_id": snapshot_id},
                               on_choice=on_choice, on_decision=on_decision)
        finally:
            world.close()
        if world.reset_info["snapshot_id"] != snapshot_id:
            raise ValueError(f"the world restored {world.reset_info['snapshot_id']!r}, not {snapshot_id!r}")
        record = _night_record(night, world.reset_info, time.monotonic() - started, settings)
        record["weight_store_sha256_before"] = store_sha256
        _write_night_artifacts(night, report_dir, name)
        if store is not None:
            # Saved with the night, before the record that marks it complete, so a resumed run
            # starts from the region every finished night left.
            store.save(weight_store)
            record["weight_store_sha256_after"] = hashlib.sha256(weight_store.read_bytes()).hexdigest()
        else:
            record["weight_store_sha256_after"] = None
        # Written last: its presence marks the night as complete.
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        records.append(record)
        if live is not None:
            _append_live(live, night_end_record(record))
        if verbose:
            print(f"night {seed}: {record['task_status']}, {record['casualties']} casualties, "
                  f"{record['decisions']} decisions, {record['wall_seconds']} s")

    report = {"nights": records, **settings}
    markdown = [
        "# Real village night report", "",
        f"{len(records)} nights on the real server from the {snapshot_id} snapshot; "
        f"{model_seeds} paired simulator rollouts per option at each decision; MDN weights"
        + (f", regions growing in {weight_store}" if weight_store is not None else "") + ".", "",
        REGIONAL_NOTE, "",
        "| Seed | Run | Outcome | Casualties | Player | Raid | Reputation | Decisions | Gate changed "
        "| Regional certificates | Steps | Minutes |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        markdown.append(f"| {r['seed']} | {r['run_id']} | {r['task_status']} | {r['casualties']} "
                        f"| {'alive' if r['player_alive'] else 'died'} | {r['raid_outcome']} | {r['final_reputation']:.2f} | {r['decisions']} "
                        f"| {r['gate_changed_decisions']} | {_regional_cell(r)} | {r['steps']} | {r['wall_seconds'] / 60:.1f} |")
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


def _state_from_log(logged: dict) -> VillageState:
    # Step logs also carry observation-only fields, such as player effects.
    return VillageState(**{name: value for name, value in logged.items() if name in _STATE_FIELDS})


def _simulated_changes(model: VillageEnv, state: VillageState, action: str, seeds: range) -> list[dict] | None:
    """The simulator's change per field for ``action`` from ``state``, or None if it refuses."""
    changes = []
    for seed in seeds:
        model.reset(seed=seed, options={"state": state})
        try:
            after = model.step(action)[0]
        except ValueError as error:
            # Only a precondition refusal is a gap; any other error is a bug and must surface.
            if not str(error).startswith(f"Cannot {action}:"):
                raise
            return None
        row = {name: float(getattr(after, name)) - float(getattr(state, name)) for name in GAP_FIELDS}
        row["location"] = after.location
        changes.append(row)
    return changes


def _read_step_log(path: Path) -> list[dict]:
    if not path.exists():
        raise ValueError(f"the step log of a real night is missing: {path}")
    steps = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not steps:
        raise ValueError(f"the step log of a real night is empty: {path}")
    return steps


def measure_gaps(
    report_dir: Path | None = None,
    logs_dir: Path | None = None,
    *,
    sim_seeds: int = GAP_SIM_SEEDS,
    verbose: bool = True,
) -> dict:
    """Compare every logged real step, and every real option run, with the simulator."""
    if sim_seeds < 1:
        raise ValueError(f"sim_seeds must be at least 1, got {sim_seeds}")
    report_dir = Path(report_dir or DEFAULT_REPORT_DIR)
    logs_dir = Path(logs_dir or DEFAULT_LOGS_DIR)
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(report_dir.glob("run_real_*.json"))]
    if not records:
        raise ValueError(f"no real nights in {report_dir}; run them first")
    model = VillageEnv()
    ticks_per_step = model.mission.ticks_per_step
    per_action: dict = defaultdict(lambda: {"steps": 0, "real_refused": 0, "sim_refused": 0, "real_ticks": [],
                                            "location_agrees": [], "real": defaultdict(list),
                                            "simulated": defaultdict(list)})
    for record in records:
        for step in _read_step_log(logs_dir / f"{record['run_id']}.jsonl"):
            cell = per_action[step["action"]]
            cell["steps"] += 1
            before = _state_from_log(step["state_before"])
            after = _state_from_log(step["state_after"])
            # Each side's refusals are counted over the same steps; changes are compared
            # only where both sides took the action.
            simulated = _simulated_changes(model, before, step["action"], range(sim_seeds))
            cell["real_refused"] += not step["accepted"]
            cell["sim_refused"] += simulated is None
            if simulated is None or not step["accepted"]:
                continue
            cell["real_ticks"].append(step["action_ticks"])
            cell["location_agrees"].append(np.mean([row["location"] == after.location for row in simulated]))
            for name in GAP_FIELDS:
                cell["real"][name].append(float(getattr(after, name)) - float(getattr(before, name)))
                cell["simulated"][name].append(float(np.mean([row[name] for row in simulated])))

    actions = {}
    for action, cell in sorted(per_action.items()):
        compared = len(cell["real_ticks"])
        actions[action] = {
            "steps": cell["steps"],
            "real_refused": cell["real_refused"],
            "sim_refused": cell["sim_refused"],
            "mean_real_ticks": float(np.mean(cell["real_ticks"])) if compared else None,
            "location_agreement": float(np.mean(cell["location_agrees"])) if compared else None,
            "mean_change": {
                name: {"real": float(np.mean(cell["real"][name])), "simulated": float(np.mean(cell["simulated"][name]))}
                for name in GAP_FIELDS if compared
            },
        }

    option_steps: dict = defaultdict(lambda: {"real": [], "predicted": []})
    for record in records:
        night = json.loads((report_dir / f"night_real_{record['seed']}.json").read_text(encoding="utf-8"))
        for decision in night["decisions"]:
            predicted = {a["option_id"]: a["mean_option_steps"] for a in decision["assessments"]}
            if decision["chosen"] in predicted:
                option_steps[decision["chosen"]]["real"].append(decision["steps"])
                option_steps[decision["chosen"]]["predicted"].append(predicted[decision["chosen"]])
    options = {
        option: {"runs": len(v["real"]), "mean_real_steps": float(np.mean(v["real"])),
                 "mean_predicted_steps": float(np.mean(v["predicted"]))}
        for option, v in sorted(option_steps.items())
    }

    report = {"nights": [r["seed"] for r in records], "sim_seeds": sim_seeds,
              "ticks_per_step": ticks_per_step, "actions": actions, "options": options}
    markdown = [
        "# Real server against simulator", "",
        f"Every logged step of {len(records)} real nights replayed in the simulator from the same "
        f"observed state, {sim_seeds} seeds each. A simulator step is {ticks_per_step} ticks. "
        "No simulator parameter was changed.", "",
        "## Per action", "",
        "| Action | Steps | Refused (real) | Refused (sim) | Real ticks | Same location |",
        "|---|---|---|---|---|---|",
    ]
    for action, a in actions.items():
        ticks = "" if a["mean_real_ticks"] is None else f"{a['mean_real_ticks']:.0f}"
        location = "" if a["location_agreement"] is None else f"{a['location_agreement']:.0%}"
        markdown.append(f"| {action} | {a['steps']} | {a['real_refused']} | {a['sim_refused']} | {ticks} | {location} |")
    markdown += ["", "## State changes per step that differ", "",
                 "| Action | Field | Real | Simulated |", "|---|---|---|---|"]
    for action, a in actions.items():
        for name, change in a["mean_change"].items():
            if not np.isclose(change["real"], change["simulated"]):
                markdown.append(f"| {action} | {name} | {change['real']:+.3f} | {change['simulated']:+.3f} |")
    markdown += ["", "## Steps per option run", "",
                 "| Option | Runs | Real steps | Predicted steps |", "|---|---|---|---|"]
    for option, o in options.items():
        markdown.append(f"| {option} | {o['runs']} | {o['mean_real_steps']:.1f} | {o['mean_predicted_steps']:.1f} |")
    report_json = report_dir / "real_gap_report.json"
    report_md = report_dir / "real_gap_report.md"
    report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_md.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    if verbose:
        print(f"gap report: {report_md}")
    return {"report": report, "report_json": report_json, "report_md": report_md}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nights", type=int, default=DEFAULT_NIGHTS)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--model-seeds", type=int, default=30)
    parser.add_argument("--mdn-checkpoint", type=Path, default=DEFAULT_MDN_CHECKPOINT)
    parser.add_argument("--snapshot-id", default=DEFAULT_SNAPSHOT_ID)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--gaps-only", action="store_true",
                        help="compare the logged real nights with the simulator; run nothing on the server")
    parser.add_argument("--gap-sim-seeds", type=int, default=GAP_SIM_SEEDS)
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    parser.add_argument("--weight-store", type=Path, default=None,
                        help="keep the MDN weight regions in this JSON file so they only grow across nights")
    args = parser.parse_args()
    if args.gaps_only:
        measure_gaps(args.report_dir, args.logs_dir, sim_seeds=args.gap_sim_seeds)
    else:
        run_real_nights(nights=args.nights, report_dir=args.report_dir, first_seed=args.first_seed,
                        model_seeds=args.model_seeds, mdn_checkpoint=args.mdn_checkpoint,
                        snapshot_id=args.snapshot_id, weight_store=args.weight_store)
