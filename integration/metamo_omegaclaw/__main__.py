"""Explain SubRep's LunarLander decisions through OmegaClaw.

Replay recorded decisions (no flights), from the direct mapping's evaluation or
from the comparison of the direct mapping and the MDN mode:

    python -m integration.metamo_omegaclaw replay \\
        --run-dir runs/lunar_lander_mdn/frozen_settings --arm mdn --mode held_out \\
        [--seeds 300139,300000,300045] [--backend synthetic|live] \\
        [--evidence-format json|metta] [--audit-path PATH] [--report-path PATH]

Run the live loop, asking for each explanation before the selected skill flies,
in the MDN mode (the default, with the comparison's settings) or the direct
mapping (with the evaluation's):

    python -m integration.metamo_omegaclaw live \\
        [--mode mdn|direct] [--settings PATH] \\
        --first-seed 300000 --steps 10 --execution held_out [--backend synthetic|live] ...

`--arm all` and `--mode all` replay every arm of the run that selects by score,
in both modes. The live backend needs Omega's WebSocket channel and records the
provider, model and Omega image it ran with; see this folder's README.md.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from integration.omegaclaw.adapter import VALID_EVIDENCE_FORMATS, OmegaRecommendationAdapter
from integration.omegaclaw.audit import JsonlAuditStore
from integration.omegaclaw.demo import VALID_STATUSES, summarize

from .controller import LIVE_MODES
from .replay import (
    COMPARISON_ARMS,
    MDN_ARMS,
    MODES,
    REPLAY_ARMS,
    CvarRecomputer,
    explain,
    load_arm,
    replay_requests,
)
from .requests import CVAR_ROUTE
from .synthetic import GroupedSyntheticBackend

# Every arm either run records that selects by score, in a fixed order.
REPLAYABLE_ARMS = tuple(dict.fromkeys((*REPLAY_ARMS, *COMPARISON_ARMS)))
# The settings each live mode runs with by default.
DEFAULT_SETTINGS = {
    "mdn": Path("experiments/lunar_lander_mdn/frozen_settings.json"),
    "direct": Path("experiments/lunar_lander_adaptive/frozen_settings.json"),
}

def _subrep_commit() -> Optional[str]:
    """The commit the run used, marked when tracked files differ from it; None outside git."""

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], capture_output=True, check=True,
            cwd=Path(__file__).resolve().parent, text=True, timeout=10,
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        changed = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return None
    if not commit:
        return None
    return f"{commit} (with uncommitted changes)" if changed else commit


MEMORY_NOTE = (
    "Omega keeps one memory for the whole run, so explanations within a run are not "
    "independent of each other."
)
NOTE = (
    "OmegaClaw explains SubRep's decisions; it does not make them. Every decision, "
    "flight and MetaMo update is SubRep's and MetaMo's own, and advisory concerns are "
    "recorded, never applied."
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m integration.metamo_omegaclaw",
        description="Explain SubRep's MO-LunarLander decisions through OmegaClaw.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    replay = commands.add_parser("replay", help="explain the recorded decisions of an evaluation run")
    replay.add_argument("--run-dir", type=Path, required=True)
    replay.add_argument("--arm", default="adaptive", choices=(*REPLAYABLE_ARMS, "all"),
                        help="all: every arm of the run that selects by score")
    replay.add_argument("--mode", default="held_out", choices=(*MODES, "all"))
    replay.add_argument("--seeds", default=None,
                        help="comma-separated decision seeds; every recorded step when omitted")

    live = commands.add_parser("live", help="run the MetaMo loop, explaining each decision before it flies")
    live.add_argument("--mode", choices=LIVE_MODES, default="mdn",
                      help="mdn (default): the MDN mode, with the comparison's settings; "
                      "direct: the direct mapping, with an evaluation's")
    live.add_argument("--settings", type=Path, default=None,
                      help="the settings file; default: the mode's frozen settings "
                      f"({DEFAULT_SETTINGS['mdn']} or {DEFAULT_SETTINGS['direct']})")
    live.add_argument("--first-seed", type=int, required=True)
    live.add_argument("--steps", type=int, default=10)
    live.add_argument("--execution", choices=MODES, default="held_out",
                      help="fly each pick from its own start, or from the held-out start")
    live.add_argument("--candidates", default=None,
                      help="override the settings' candidate set (ci needs no PPO checkpoint)")

    for command, default_name in ((replay, "lunar_lander_replay"), (live, "lunar_lander_live")):
        command.add_argument("--backend", choices=("synthetic", "live"), default="synthetic")
        command.add_argument("--evidence-format", choices=VALID_EVIDENCE_FORMATS, default="json",
                             help="how the request is written into the prompt; JSON by default")
        command.add_argument("--audit-path", default=f"runs/omegaclaw_lunar_lander/{default_name}.jsonl")
        command.add_argument("--report-path", default=f"runs/omegaclaw_lunar_lander/{default_name}.json")
        command.add_argument("--host", default="127.0.0.1")
        command.add_argument("--port", type=int, default=8765)
        command.add_argument("--path", default="/agent")
        command.add_argument("--token", default=os.environ.get("SUBREP_OMEGA_TOKEN", ""))
        command.add_argument("--timeout", type=float, default=120.0)
        command.add_argument("--provider", default=None)
        command.add_argument("--model", default=None)
        command.add_argument("--omega-image", default=None)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.backend == "live":
        missing = [
            flag
            for flag, value in (
                ("--provider", args.provider),
                ("--model", args.model),
                ("--omega-image", args.omega_image),
            )
            if not (value and value.strip())
        ]
        if missing:
            parser.error(f"live runs must record {', '.join(missing)} so the report shows what was tested")
        if not args.token:
            parser.error("the live backend needs --token or the SUBREP_OMEGA_TOKEN environment variable")
    if args.command == "live" and args.steps < 1:
        parser.error("--steps must be at least 1")

    audit = JsonlAuditStore(args.audit_path)
    if args.backend == "synthetic":
        return _run(args, GroupedSyntheticBackend(), audit)

    from integration.omegaclaw.websocket_gateway import OmegaWebSocketGateway

    gateway = OmegaWebSocketGateway(host=args.host, port=args.port, token=args.token, path=args.path)
    with gateway:
        print(f"Waiting for Omega at {gateway.url}")
        return _run(args, gateway, audit)


def _run(args: argparse.Namespace, backend: Any, audit: JsonlAuditStore) -> int:
    adapter = OmegaRecommendationAdapter(
        backend=backend, audit_store=audit, timeout_seconds=args.timeout,
        evidence_format=args.evidence_format,
    )
    report: dict[str, Any] = {
        "report_type": f"omegaclaw_lunar_lander_{args.command}",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "backend": args.backend,
        "evidence_format": args.evidence_format,
        "provider": args.provider,
        "model": args.model,
        "omega_image": args.omega_image,
        "subrep_commit": _subrep_commit(),
        "audit_path": str(args.audit_path),
        "note": NOTE,
        "omega_memory": MEMORY_NOTE,
    }
    if args.command == "replay":
        results = _replay(args, adapter.recommend, report)
    else:
        results = _live(args, adapter.recommend, report)
    report["results"] = results
    # A live entry has no outcome when the explain call itself raised; the
    # adapter returns backend_error instead of raising, so this is rare.
    report["summary"] = summarize([item for item in results if item["outcome"]])
    report["summary"]["explain_call_error_count"] = sum(1 for item in results if not item["outcome"])

    path = Path(args.report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    statuses = [item["outcome"]["status"] if item["outcome"] else "error" for item in results]
    counts = {status: statuses.count(status) for status in sorted(set(statuses))}
    print(f"{len(results)} decisions explained: {counts}; report: {path}; audit: {args.audit_path}")
    return 0 if all(status in VALID_STATUSES for status in statuses) else 1


def _replay(args: argparse.Namespace, recommend: Callable, report: dict) -> list[dict]:
    modes = MODES if args.mode == "all" else (args.mode,)
    if args.arm == "all":
        # Every replayable arm this run recorded, in any of the modes asked for.
        arms = tuple(
            arm for arm in REPLAYABLE_ARMS
            if any((Path(args.run_dir) / mode / f"{arm}.json").is_file() for mode in modes)
        )
    else:
        arms = (args.arm,)
    seeds = None if args.seeds is None else [int(s) for s in args.seeds.split(",") if s.strip()]
    run_info = Path(args.run_dir) / "run_info.json"
    report["replay"] = {
        "run_dir": str(args.run_dir),
        "arms": list(arms),
        "modes": list(modes),
        "seeds": seeds,
        "run_settings_sha256": (
            json.loads(run_info.read_text(encoding="utf-8")).get("settings_sha256")
            if run_info.is_file()
            else None
        ),
    }
    recomputer: Optional[CvarRecomputer] = None
    results: list[dict] = []
    for mode in modes:
        for arm in arms:
            record = load_arm(args.run_dir, mode, arm)
            if recomputer is None and arm in MDN_ARMS and _admits_by_cvar(record):
                recomputer = CvarRecomputer.for_run(args.run_dir)
            items = replay_requests(record, seeds=seeds, cvar=recomputer)
            results.extend(explain(items, recommend))
    report["replay"]["cvar_values_recomputed"] = recomputer is not None
    return results


def _admits_by_cvar(record: dict) -> bool:
    return any(
        c["admitted"] and c.get("admission_route") == CVAR_ROUTE
        for step in record["steps"]
        for c in step["candidates"]
    )


def _live(args: argparse.Namespace, recommend: Callable, report: dict) -> list[dict]:
    from .controller import run_live

    path = args.settings or DEFAULT_SETTINGS[args.mode]
    if args.mode == "mdn":
        from experiments.lunar_lander_mdn.loop import load_settings
    else:
        from experiments.lunar_lander_adaptive.run_evaluation import load_settings

    settings = load_settings(path)
    offset = 0 if args.execution == "same_seed" else int(settings["held_out_execution_offset"])
    run = run_live(
        settings,
        first_seed=args.first_seed,
        steps=args.steps,
        flight_seed_offset=offset,
        explain=recommend,
        candidates=args.candidates,
        mode=args.mode,
    )
    report["live"] = {
        "mode": run["mode"],
        "settings": str(path),
        "settings_content": settings,
        "first_seed": args.first_seed,
        "steps": args.steps,
        "execution": args.execution,
        "flight_seed_offset": offset,
        "demo_argv": run["argv"],
        # The loop's own records, so each explanation traces to its flight by step.
        "step_records": run["steps"],
    }
    results = []
    for entry in run["controller"].explanations:
        results.append(
            {
                "scenario": f"live/step{entry['step']}/seed{entry['decision_seed']}",
                "evidence_label": "OBSERVED",
                **entry,
            }
        )
    return results


if __name__ == "__main__":
    sys.exit(main())
