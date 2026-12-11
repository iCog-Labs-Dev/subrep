"""Explain SubRep's LunarLander decisions through OmegaClaw.

Replay recorded decisions (no flights):

    python -m integration.omegaclaw.lunar_lander replay \\
        --run-dir runs/lunar_lander_adaptive/frozen_settings --arm adaptive --mode held_out \\
        [--seeds 5002,5032,5034,5008] [--backend synthetic|live] \\
        [--audit-path PATH] [--report-path PATH]

Run the live loop, asking for each explanation before the selected skill flies:

    python -m integration.omegaclaw.lunar_lander live \\
        --settings experiments/lunar_lander_adaptive/frozen_settings.json \\
        --first-seed 5000 --steps 10 --execution held_out [--backend synthetic|live] ...

`--arm all` and `--mode all` replay every arm that selects by score, in both
modes. The live backend needs Omega's WebSocket channel and records the
provider, model and Omega image it ran with; see the OmegaClaw README.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from ..adapter import OmegaRecommendationAdapter
from ..audit import JsonlAuditStore
from ..demo import VALID_STATUSES, _subrep_commit, summarize
from .replay import MODES, REPLAY_ARMS, explain, load_arm, replay_requests
from .synthetic import GroupedSyntheticBackend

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
        prog="python -m integration.omegaclaw.lunar_lander",
        description="Explain SubRep's MO-LunarLander decisions through OmegaClaw.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    replay = commands.add_parser("replay", help="explain the recorded decisions of an evaluation run")
    replay.add_argument("--run-dir", type=Path, required=True)
    replay.add_argument("--arm", default="adaptive", choices=(*REPLAY_ARMS, "all"))
    replay.add_argument("--mode", default="held_out", choices=(*MODES, "all"))
    replay.add_argument("--seeds", default=None,
                        help="comma-separated decision seeds; every recorded step when omitted")

    live = commands.add_parser("live", help="run the MetaMo loop, explaining each decision before it flies")
    live.add_argument("--settings", type=Path, required=True, help="an evaluation settings file")
    live.add_argument("--first-seed", type=int, required=True)
    live.add_argument("--steps", type=int, default=10)
    live.add_argument("--execution", choices=MODES, default="held_out",
                      help="fly each pick from its own start, or from the held-out start")
    live.add_argument("--candidates", default=None,
                      help="override the settings' candidate set (ci needs no PPO checkpoint)")

    for command, default_name in ((replay, "lunar_lander_replay"), (live, "lunar_lander_live")):
        command.add_argument("--backend", choices=("synthetic", "live"), default="synthetic")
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

    from ..websocket_gateway import OmegaWebSocketGateway

    gateway = OmegaWebSocketGateway(host=args.host, port=args.port, token=args.token, path=args.path)
    with gateway:
        print(f"Waiting for Omega at {gateway.url}")
        return _run(args, gateway, audit)


def _run(args: argparse.Namespace, backend: Any, audit: JsonlAuditStore) -> int:
    adapter = OmegaRecommendationAdapter(backend=backend, audit_store=audit, timeout_seconds=args.timeout)
    report: dict[str, Any] = {
        "report_type": f"omegaclaw_lunar_lander_{args.command}",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "backend": args.backend,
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
    arms = REPLAY_ARMS if args.arm == "all" else (args.arm,)
    modes = MODES if args.mode == "all" else (args.mode,)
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
    results: list[dict] = []
    for mode in modes:
        for arm in arms:
            items = replay_requests(load_arm(args.run_dir, mode, arm), seeds=seeds)
            results.extend(explain(items, recommend))
    return results


def _live(args: argparse.Namespace, recommend: Callable, report: dict) -> list[dict]:
    from experiments.lunar_lander_adaptive.run_evaluation import load_settings

    from .controller import run_live

    settings = load_settings(args.settings)
    offset = 0 if args.execution == "same_seed" else int(settings["held_out_execution_offset"])
    run = run_live(
        settings,
        first_seed=args.first_seed,
        steps=args.steps,
        flight_seed_offset=offset,
        explain=recommend,
        candidates=args.candidates,
    )
    report["live"] = {
        "settings": str(args.settings),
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
