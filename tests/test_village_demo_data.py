"""Tests for the helpers behind the village Streamlit page."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import pytest

pytest.importorskip("hyperon")

from demo.run_village_night import POLICIES, SCENARIOS, run_comparison
from demo.run_village_pipeline import run_pipeline
from utils.village_demo_data import (
    certification_matrix,
    gap_action_rows,
    gap_change_rows,
    load_village_artifacts,
    motive_trajectory,
    night_timeline,
    policy_comparison,
    real_night_rows,
)
from village_sim.motives import MOTIVE_NAMES
from village_sim.options import TORCH_CORRIDOR, TRADE_MENU_HOTKEYS


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("village_demo")
    run_pipeline(
        root / "data", root / "report",
        partitions=("dusk", "night_calm"), options=(TORCH_CORRIDOR, TRADE_MENU_HOTKEYS), verbose=False,
    )
    run_comparison(nights=1, report_dir=root / "report", model_seeds=3, mdn_checkpoint=None, verbose=False)
    return load_village_artifacts(root / "data", root / "report", root / "missing_mdn.json", root / "missing_real")


def test_every_artifact_is_loaded_and_missing_ones_are_none(artifacts):
    assert artifacts["manifest"]["counts"]["evaluated"] == 4
    assert artifacts["admission_report"]["total_attempted"] == 4
    assert set(artifacts["nights"]) == {"calm_dusk", "raid_at_dusk", "patrol_at_dusk"}
    assert artifacts["mdn"] is None
    assert artifacts["real_night_report"] is None and artifacts["real_gap_report"] is None
    assert artifacts["real_nights"] == {}


def test_the_certification_matrix_has_a_cell_per_option_and_situation(artifacts):
    rows = {row["option"]: row for row in certification_matrix(artifacts["admission_report"])}
    assert set(rows) == {"torch_corridor_v1", "trade_menu_hotkeys_v1"}
    for row in rows.values():
        for partition in ("dusk", "night_calm"):
            assert row[partition].split(" ")[0] in {"CDS", "PDS", "rejected"}


def test_policy_comparison_covers_every_scenario_and_policy(artifacts):
    rows = policy_comparison(artifacts["night_report"])
    assert len(rows) == len(SCENARIOS) * len(POLICIES)
    assert all(set(MOTIVE_NAMES) <= set(row) for row in rows)
    for row in rows:
        changed, decisions = (int(n) for n in row["gate changed"].split("/"))
        assert 0 <= changed <= decisions
        assert isinstance(row["options run"], str)


def test_the_timeline_names_the_admitting_gate_and_the_ungated_pick():
    def decision(chosen, scores):
        assessments = [{"option_id": option, "gate": gate, "score": score} for option, gate, score in scores]
        return {"world_tick": 12000, "partition": "dusk", "chosen": chosen, "assessments": assessments,
                "score": None, "steps": 3, "events": []}

    night = {"decisions": [
        decision("b_v1", [("a_v1", None, 0.5), ("b_v1", "CDS", 0.3)]),
        decision("protected_wait_v1", [("a_v1", None, -0.2)]),
    ]}
    rows = night_timeline(night)
    assert [(row["chosen"], row["gate"], row["ungated pick"]) for row in rows] == [
        ("b", "CDS", "a"),
        ("protected_wait", "", "protected_wait"),
    ]


def test_real_nights_and_gaps_are_loaded_and_shaped(tmp_path, artifacts):
    real = tmp_path / "real"
    real.mkdir()
    record = {"seed": 0, "run_id": "run-0", "task_status": "delivered", "casualties": 0, "player_alive": False,
              "raid_outcome": "none",
              "final_reputation": 0.6, "gate_changed_decisions": 2, "decisions": 9, "steps": 110,
              "wall_seconds": 1800.0}
    gaps = {"ticks_per_step": 100, "sim_seeds": 30, "options": {}, "actions": {
        "cheap_trade": {"steps": 2, "real_refused": 0, "sim_refused": 0, "mean_real_ticks": 100.0,
                        "location_agreement": 1.0,
                        "mean_change": {"book_price": {"real": 0.0, "simulated": -1.0},
                                        "emeralds": {"real": -1.0, "simulated": -1.0}}},
    }}
    (real / "real_night_report.json").write_text(json.dumps({"nights": [record]}), encoding="utf-8")
    (real / "real_gap_report.json").write_text(json.dumps(gaps), encoding="utf-8")
    (real / "night_real_0.json").write_text(json.dumps(artifacts["nights"]["calm_dusk"]), encoding="utf-8")

    loaded = load_village_artifacts(tmp_path / "data", tmp_path / "report", tmp_path / "mdn.json", real)

    assert set(loaded["real_nights"]) == {"real_0"}
    assert real_night_rows(loaded["real_night_report"]) == [{
        "seed": 0, "run": "run-0", "outcome": "delivered", "casualties": 0, "player": "died", "raid": "none",
        "reputation": 0.6,
        "gate changed": "2/9", "steps": 110, "minutes": 30.0,
    }]
    assert gap_action_rows(loaded["real_gap_report"])[0]["real ticks (simulator 100)"] == 100.0
    assert gap_change_rows(loaded["real_gap_report"]) == [
        {"action": "cheap_trade", "field": "book_price", "real": 0.0, "simulator": -1.0},
    ]


def test_timeline_and_trajectory_follow_the_night(artifacts):
    night = artifacts["nights"]["raid_at_dusk"]
    timeline = night_timeline(night)
    assert timeline and all("chosen" in row for row in timeline)
    trajectory = motive_trajectory(night)
    assert len(trajectory) == len(night["decisions"])
    assert [row["tick"] for row in trajectory] == sorted(row["tick"] for row in trajectory)


def test_the_streamlit_page_compiles():
    py_compile.compile(str(Path("demo/streamlit_village_demo.py")), doraise=True)
