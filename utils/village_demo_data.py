"""
Read the village demo artifacts and shape them for presentation.

Everything here is read-only: the certification pipeline, the night report and
the MDN training script write the artifacts; these helpers only load and
reshape them for the Streamlit page.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from village_sim.motives import MOTIVE_NAMES

DEFAULT_DATA_DIR = Path("data/village")
DEFAULT_REPORT_DIR = Path("demo/artifacts/village")
DEFAULT_REAL_REPORT_DIR = Path("demo/artifacts/village_real")
DEFAULT_MDN_MANIFEST = Path("models/village_mdn.json")
PROTECTED_WAIT_ID = "protected_wait_v1"


def _read_json(path: Path) -> Any | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_village_artifacts(
    data_dir: Path = DEFAULT_DATA_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    mdn_manifest: Path = DEFAULT_MDN_MANIFEST,
    real_report_dir: Path = DEFAULT_REAL_REPORT_DIR,
) -> dict:
    """Load whichever village artifacts exist; missing ones are None."""
    data_dir, report_dir, real_report_dir = Path(data_dir), Path(report_dir), Path(real_report_dir)
    return {
        "manifest": _read_json(data_dir / "manifest.json"),
        "admission_report": _read_json(report_dir / "admission_report.json"),
        "night_report": _read_json(report_dir / "night_report.json"),
        "nights": _read_nights(report_dir),
        "mdn": _read_json(Path(mdn_manifest)),
        "real_night_report": _read_json(real_report_dir / "real_night_report.json"),
        "real_gap_report": _read_json(real_report_dir / "real_gap_report.json"),
        "real_nights": _read_nights(real_report_dir),
    }


def _read_nights(report_dir: Path) -> dict:
    return {
        path.stem.removeprefix("night_"): json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(report_dir.glob("night_*.json"))
        if path.stem != "night_report"
    }


def _ungated_pick(decision: dict) -> str:
    """The option an ungated pick takes: the best score among all assessed ones, if positive.

    Mirrors ``_ungated_choice`` in demo/run_village_night.py over the saved
    decision; keep the two in step.
    """
    if not decision["assessments"]:
        return PROTECTED_WAIT_ID
    best = sorted(decision["assessments"], key=lambda a: (-a["score"], a["option_id"]))[0]
    return best["option_id"] if best["score"] > 0.0 else PROTECTED_WAIT_ID


def certification_matrix(admission_report: dict) -> list[dict]:
    """One row per option, one cell per partition: the gate or 'rejected', with the lower bound."""
    rows: dict[str, dict] = {}
    for entry in admission_report.get("audit_entries", []):
        option_id, partition = entry["skill_id"].split("@", 1)
        evaluations = entry.get("gate_evaluations") or []
        bound = evaluations[0]["lhs"] if evaluations else None
        result = entry["gate_type"] if entry["admitted"] else "rejected"
        rows.setdefault(option_id, {"option": option_id})[partition] = (
            result if bound is None else f"{result} ({bound:+.3f})"
        )
    return list(rows.values())


def policy_comparison(night_report: dict) -> list[dict]:
    """One row per scenario and policy with outcomes at sunrise."""
    rows = []
    for scenario, policies in night_report.get("scenarios", {}).items():
        for policy, summary in policies.items():
            rows.append({
                "scenario": scenario,
                "policy": policy,
                "delivered": summary["delivered_rate"],
                "casualties": summary["mean_casualties"],
                "raids": ", ".join(f"{k} {v}" for k, v in summary["raid_outcomes"].items()),
                "reputation": summary["mean_final_reputation"],
                "gate changed": f"{summary['gate_changed_decisions']}/{summary['decisions']}",
                "options run": ", ".join(f"{k.removesuffix('_v1')} {v}" for k, v in summary["options_run"].items()),
                **summary["mean_final_phi"],
            })
    return rows


def night_timeline(night: dict) -> list[dict]:
    """The decisions that did something: options run, or waits during which events happened."""
    rows = []
    for decision in night["decisions"]:
        if decision["chosen"] == PROTECTED_WAIT_ID and not decision["assessments"] and not decision["events"]:
            continue
        admitted = [a["option_id"].removesuffix("_v1") for a in decision["assessments"] if a["gate"]]
        gates = {a["option_id"]: a["gate"] for a in decision["assessments"]}
        rows.append({
            "tick": decision["world_tick"],
            "situation": decision["partition"],
            "weights from": decision.get("weight_source", "scenario"),
            "admitted": ", ".join(admitted) or "none",
            "chosen": decision["chosen"].removesuffix("_v1"),
            "gate": gates.get(decision["chosen"]) or "",
            "ungated pick": _ungated_pick(decision).removesuffix("_v1"),
            "score": decision["score"],
            "steps": decision["steps"],
            "events": ", ".join(decision["events"]),
        })
    return rows


def motive_trajectory(night: dict) -> list[dict]:
    """The six motives after every decision, keyed by world tick."""
    return [
        {"tick": decision["world_tick"], **dict(zip(MOTIVE_NAMES, decision["phi_after"]))}
        for decision in night["decisions"]
    ]


def real_night_rows(real_night_report: dict) -> list[dict]:
    """One row per night run on the real server."""
    return [
        {
            "seed": night["seed"],
            "run": night["run_id"],
            "outcome": night["task_status"],
            "casualties": night["casualties"],
            "player": "alive" if night["player_alive"] else "died",
            "raid": night["raid_outcome"],
            "reputation": night["final_reputation"],
            "gate changed": f"{night['gate_changed_decisions']}/{night['decisions']}",
            "steps": night["steps"],
            "minutes": round(night["wall_seconds"] / 60.0, 1),
        }
        for night in real_night_report["nights"]
    ]


def gap_action_rows(gap_report: dict) -> list[dict]:
    """One row per action: how often each side refused it, its real ticks and location agreement."""
    return [
        {
            "action": action,
            "steps": cell["steps"],
            "refused (real)": cell["real_refused"],
            "refused (simulator)": cell["sim_refused"],
            f"real ticks (simulator {gap_report['ticks_per_step']})": cell["mean_real_ticks"],
            "same location": cell["location_agreement"],
        }
        for action, cell in gap_report["actions"].items()
    ]


def gap_change_rows(gap_report: dict) -> list[dict]:
    """The per-step state changes on which the real server and the simulator differ.

    Changes that agree up to floating-point rounding are left out.
    """
    return [
        {"action": action, "field": name, "real": change["real"], "simulator": change["simulated"]}
        for action, cell in gap_report["actions"].items()
        for name, change in cell["mean_change"].items()
        if not math.isclose(change["real"], change["simulated"], rel_tol=1e-5, abs_tol=1e-8)
    ]
