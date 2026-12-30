from __future__ import annotations

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

import demo.run_village_real_nights as real_nights
from village_sim.env import VillageEnv
from village_sim.night import Assessment, Choice, Decision
from village_sim.options import OPTIONS
from village_sim.state import dusk_state
from village_sim.weights import ScenarioWeights, WeightView, scenario_weights


class _FakeServerWorld:
    """Restores a snapshot and reports it the way the real adapter's reset does."""

    def __init__(self, snapshot_id, fail_on_step=False):
        self.env = VillageEnv()
        self.snapshot_id = snapshot_id
        self.fail_on_step = fail_on_step
        self.resets = []
        self.closed = False

    @property
    def metadata(self):
        return self.env.metadata

    @property
    def state(self):
        return self.env.state

    def reset(self, seed=None, options=None):
        if not options or "state" in options:
            raise ValueError("this world only restores snapshots")
        self.resets.append(options["snapshot_id"])
        state, _ = self.env.reset(seed=seed, options={"state": dusk_state()})
        return state, {
            "snapshot_id": options["snapshot_id"],
            "run_id": f"run-{seed}",
            "digest": "d" * 64,
            "seed": 987654321,
            "requested_seed": seed,
        }

    def step(self, action):
        if self.fail_on_step:
            raise RuntimeError("sidecar link failed")
        return self.env.step(action)

    def close(self):
        self.closed = True


@pytest.fixture
def schedule_weights(monkeypatch):
    # Stands in for the MDN, whose checkpoint is generated locally and not tracked.
    monkeypatch.setattr(real_nights, "load_weight_model", lambda path: (ScenarioWeights(), None))


def _region_weights(state):
    """The schedule's weights with a W_x region around them, as the MDN serves."""
    weights = scenario_weights(state)
    return WeightView(source="mdn", weights=weights, support_values=np.minimum(1.0, weights + 0.05),
                      alpha=50.0 * weights, context=np.zeros(3))


@pytest.fixture
def region_weights(monkeypatch):
    monkeypatch.setattr(real_nights, "load_weight_model", lambda path: (_region_weights, None))


def _run(tmp_path, worlds, **kwargs):
    def make_world(snapshot_id):
        world = _FakeServerWorld(snapshot_id, **kwargs)
        worlds.append(world)
        return world

    return real_nights.run_real_nights(nights=2, report_dir=tmp_path, model_seeds=3,
                                       make_world=make_world, verbose=False)


def test_real_nights_write_their_files_and_record_each_reset(tmp_path, schedule_weights):
    worlds = []
    out = _run(tmp_path, worlds)

    assert [w.resets for w in worlds] == [["dusk_v2"], ["dusk_v2"]]
    assert all(w.closed for w in worlds)
    for seed in (0, 1):
        for name in ("night_real_{}.json", "night_real_{}_certificates.metta",
                     "night_real_{}_evidence.jsonl", "run_real_{}.json"):
            assert (tmp_path / name.format(seed)).stat().st_size > 0
    records = out["report"]["nights"]
    assert [r["seed"] for r in records] == [0, 1]
    for record in records:
        assert record["run_id"] == f"run-{record['seed']}"
        assert record["reset_digest"] == "d" * 64
        assert record["world_seed"] == 987654321
        assert record["snapshot_id"] == "dusk_v2"
        assert 0 <= record["gate_changed_decisions"] <= record["decisions"]
        assert record["decisions"] > 0 and record["steps"] > 0
        assert isinstance(record["player_alive"], bool)
    markdown = out["report_md"].read_text(encoding="utf-8")
    assert "run-0" in markdown and "### Night 1" in markdown and "Ungated pick" in markdown
    assert all(record["regional_certificates"] == 0 for record in records)
    assert real_nights.REGIONAL_NOTE in markdown and "| full simplex |" in markdown


def test_certificates_over_the_mdn_region_are_counted_and_shown_as_regional(tmp_path, region_weights):
    out = _run(tmp_path, [])

    records = out["report"]["nights"]
    assert sum(record["certificates"] for record in records) > 0
    assert all(record["regional_certificates"] == record["certificates"] for record in records)
    markdown = out["report_md"].read_text(encoding="utf-8")
    assert "| regional W_x |" in markdown and "| full simplex |" not in markdown
    for record in records:
        assert f"| {record['regional_certificates']}/{record['certificates']} |" in markdown


def test_a_night_recorded_before_the_regional_count_shows_a_dash():
    assert real_nights._regional_cell({"certificates": 4}) == "-"
    assert real_nights._regional_cell({"certificates": 4, "regional_certificates": 3}) == "3/4"


def _assessment(option_id, gate, score):
    return Assessment(option_id=option_id, gate=gate, mean_delta_r=score, mean_delta_n=(0.0,) * 6,
                      lower_bound=score, mean_option_steps=1.0,
                      score=score,
                      mean_raw_r=score, mean_raw_n=(0.0,) * 6,
                      mean_baseline_r=0.0, mean_baseline_n=(0.0,) * 6,
                      robust_score=score, baseline_robust_score=0.0,
                      cvar=None)


def test_a_choice_is_shown_with_its_weights_gates_and_pick():
    choice = Choice(
        index=2, world_tick=13545, partition="night_calm",
        weights=(0.39, 0.16, 0.18, 0.17, 0.05, 0.05),
        assessments=(_assessment("safe_sprint_path_follow_v1", "CDS", 1.445),
                     _assessment("swing_gate_barricade_v1", "PDS", 0.01),
                     _assessment("torch_corridor_v1", None, -0.119)),
        chosen="safe_sprint_path_follow_v1", score=1.445,
    )
    assert real_nights.choice_lines(choice) == [
        "decision 2 · tick 13545 · night_calm",
        "  weights  Safety 0.39 · Reputation 0.16 · DeadlineSlack 0.18 · InventoryValue 0.17 "
        "· Sustainability 0.05 · Infrastructure 0.05",
        "  passed   safe_sprint_path_follow CDS +1.445 · swing_gate_barricade PDS +0.010",
        "  refused  torch_corridor -0.119",
        "  chosen   safe_sprint_path_follow (CDS over full simplex, score +1.445)",
    ]


def test_a_choice_certified_over_the_mdn_region_is_shown_as_regional():
    choice = Choice(index=0, world_tick=12000, partition="dusk", weights=(1 / 6,) * 6,
                    assessments=(_assessment("golem_then_torches_v1", "CDS", 0.039),),
                    chosen="golem_then_torches_v1", score=0.039, support_values=(0.4,) * 6)
    assert real_nights.choice_lines(choice)[-1] == "  chosen   golem_then_torches (CDS over regional W_x, score +0.039)"


def test_a_protected_wait_is_shown_as_nothing_beating_waiting():
    choice = Choice(index=5, world_tick=14668, partition="night_attack", weights=(1 / 6,) * 6,
                    assessments=(_assessment("return_to_village_v1", None, -0.053),),
                    chosen="protected_wait_v1", score=-0.053)
    lines = real_nights.choice_lines(choice)
    assert lines[2] == "  passed   none"
    assert lines[-1] == "  chosen   protected_wait (no certified skill beats waiting)"


def test_a_verbose_run_prints_every_choice_as_it_is_made(tmp_path, schedule_weights, capsys):
    real_nights.run_real_nights(nights=1, report_dir=tmp_path, model_seeds=3,
                                make_world=lambda snapshot_id: _FakeServerWorld(snapshot_id))
    record = json.loads((tmp_path / "run_real_0.json").read_text(encoding="utf-8"))
    output = capsys.readouterr().out
    assert output.count("  chosen   ") == record["decisions"]
    assert output.count("  effect   ") == record["decisions"]
    assert output.startswith("decision 0 · tick ")


def _decision(steps, events, phi_before, phi_after):
    return Decision(index=4, world_tick=15000, partition="night_attack", weight_source="mdn",
                    weights=(1 / 6,) * 6, support_values=None, assessments=(), chosen="protected_wait_v1",
                    score=None, steps=steps, payoff=0.0, events=events,
                    phi_before=phi_before, phi_after=phi_after)


def test_an_effect_is_shown_with_its_steps_events_and_the_motives_it_moved():
    moved = _decision(14, ("iron_golem_spawned", "light_level_increased", "light_level_increased"),
                      (0.5, 0.2, 0.3, 0.1, 0.4, 0.0), (0.45, 0.2, 0.4002, 0.1, 0.4, 0.0))
    assert real_nights.effect_line(moved) == (
        "  effect   14 steps · iron_golem_spawned, light_level_increased x2 · Safety -0.050 · DeadlineSlack +0.100")
    after = dusk_state()
    assert real_nights.effect_record(moved, night=3, state=after) == {
        "type": "effect", "night": 3, "index": 4,
        "effect": {"steps": 14, "events": ["iron_golem_spawned", "light_level_increased x2"],
                   "motive_changes": {"Safety": -0.05, "DeadlineSlack": 0.1}},
        "state": real_nights.state_record(after),
    }
    still = _decision(3, (), (0.5,) * 6, (0.5,) * 6)
    assert real_nights.effect_line(still) == "  effect   3 steps · no events · no motive change"


def test_the_state_record_holds_plain_json_values_the_sidebar_shows():
    state = dusk_state()
    state = replace(state, player_health=np.float32(13.5), hostiles=np.int64(2),
                    villager_health=(20.0, 0.0, 12.0, 20.0))
    record = real_nights.state_record(state)
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    assert (record["player_health"], record["hostiles"], record["villagers_alive"]) == (13.5, 2, 3)
    assert type(record["player_health"]) is float and type(record["hostiles"]) is int


def test_every_skill_has_a_plain_language_summary():
    assert set(real_nights.SKILL_SUMMARIES) == set(OPTIONS)
    assert all(summary.strip() for summary in real_nights.SKILL_SUMMARIES.values())


def test_a_choice_record_carries_the_same_facts_as_its_terminal_lines():
    chosen = Choice(index=0, world_tick=12000, partition="dusk", weights=(1 / 6,) * 6,
                    assessments=(_assessment("golem_then_torches_v1", "CDS", 0.039),
                                 _assessment("torch_corridor_v1", None, -0.119)),
                    chosen="golem_then_torches_v1", score=0.039, support_values=(0.4,) * 6)
    state = dusk_state()
    record = real_nights.choice_record(chosen, night=2, state=state)
    assert record == {
        "type": "choice", "night": 2, "index": 0, "tick": 12000, "phase": "dusk",
        "weights": dict(zip(real_nights.MOTIVE_NAMES, (1 / 6,) * 6)),
        "passed": [{"name": "golem_then_torches", "gate": "CDS", "score": 0.039}],
        "refused": [{"name": "torch_corridor", "score": -0.119}],
        "chosen": "golem_then_torches", "chosen_summary": real_nights.SKILL_SUMMARIES["golem_then_torches_v1"],
        "chosen_gate": "CDS", "chosen_score": 0.039, "over": "regional W_x",
        "state": real_nights.state_record(state),
    }
    waited = Choice(index=5, world_tick=14668, partition="night_attack", weights=(1 / 6,) * 6,
                    assessments=(_assessment("return_to_village_v1", None, -0.053),),
                    chosen="protected_wait_v1", score=-0.053)
    record = real_nights.choice_record(waited, night=2, state=state)
    assert (record["chosen"], record["chosen_gate"], record["chosen_score"]) == ("protected_wait", None, None)


def test_the_live_file_tells_the_current_night_from_its_start_to_its_outcome(
        tmp_path, schedule_weights, monkeypatch):
    live = tmp_path / "live" / "decisions.jsonl"
    monkeypatch.setenv(real_nights.LIVE_DECISIONS_ENV, str(live))
    worlds = []

    def make_world(snapshot_id):
        worlds.append(_FakeServerWorld(snapshot_id))
        return worlds[-1]

    real_nights.run_real_nights(nights=2, report_dir=tmp_path / "report", model_seeds=3, verbose=False,
                                make_world=make_world)
    record = json.loads((tmp_path / "report" / "run_real_1.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in live.read_text(encoding="utf-8").splitlines()]
    assert {row["night"] for row in rows} == {1}
    assert rows[0] == {"type": "night_start", "night": 1, "snapshot_id": real_nights.DEFAULT_SNAPSHOT_ID,
                       "mission": {"books_required": 3, "protected_villagers": 4,
                                   "dusk_tick": 12000, "sunrise_tick": 23000}}
    assert rows[-1] == {"type": "night_end", "night": 1, "task_status": record["task_status"],
                        "casualties": record["casualties"], "decisions": record["decisions"],
                        "wall_seconds": record["wall_seconds"]}
    # Each effect follows its own choice, before the next choice is made.
    assert [(row["type"], row["index"]) for row in rows[1:-1]] == [
        (kind, index) for index in range(record["decisions"]) for kind in ("choice", "effect")]
    choices = [row for row in rows if row["type"] == "choice"]
    effects = [row for row in rows if row["type"] == "effect"]
    # A choice carries the state it was made in, an effect the state its option left:
    # the next choice starts from it, and the last one from the night's end.
    assert choices[0]["state"] == real_nights.state_record(dusk_state())
    for effect, next_choice in zip(effects, choices[1:]):
        assert effect["state"] == next_choice["state"]
    assert effects[-1]["state"] == real_nights.state_record(worlds[-1].state)


def test_a_relative_live_file_is_taken_from_the_repository_root(monkeypatch):
    monkeypatch.delenv(real_nights.LIVE_DECISIONS_ENV, raising=False)
    assert real_nights.live_decisions_path() is None
    monkeypatch.setenv(real_nights.LIVE_DECISIONS_ENV, "demo/artifacts/live.jsonl")
    assert real_nights.live_decisions_path() == real_nights.REPO_ROOT / "demo" / "artifacts" / "live.jsonl"


def test_real_nights_are_reproducible_for_the_same_seeds(tmp_path, schedule_weights):
    _run(tmp_path / "a", [])
    _run(tmp_path / "b", [])
    for seed in (0, 1):
        name = f"night_real_{seed}.json"
        first = json.loads((tmp_path / "a" / name).read_text(encoding="utf-8"))
        second = json.loads((tmp_path / "b" / name).read_text(encoding="utf-8"))
        assert first["decisions"] == second["decisions"]


def test_a_second_run_skips_completed_nights(tmp_path, schedule_weights):
    _run(tmp_path, [])
    worlds = []
    out = _run(tmp_path, worlds)

    assert worlds == []
    assert [r["seed"] for r in out["report"]["nights"]] == [0, 1]
    assert "### Night 0" in out["report_md"].read_text(encoding="utf-8")


def test_a_resumed_run_refuses_nights_certified_another_way(tmp_path, schedule_weights):
    _run(tmp_path, [])
    worlds = []
    with pytest.raises(ValueError, match="was run with"):
        real_nights.run_real_nights(nights=2, report_dir=tmp_path, model_seeds=4,
                                    make_world=lambda snapshot_id: worlds.append(snapshot_id), verbose=False)
    assert worlds == []


def test_a_failed_night_raises_and_leaves_no_files(tmp_path, schedule_weights):
    worlds = []
    with pytest.raises(RuntimeError, match="sidecar link failed"):
        _run(tmp_path, worlds, fail_on_step=True)

    assert worlds[0].closed
    assert list(tmp_path.glob("*real_0*")) == []


def test_an_unusable_mdn_checkpoint_stops_before_any_night(tmp_path):
    worlds = []
    with pytest.raises(ValueError, match="cannot be used"):
        real_nights.run_real_nights(nights=1, report_dir=tmp_path, model_seeds=3,
                                    mdn_checkpoint=tmp_path / "missing.pth",
                                    make_world=lambda snapshot_id: worlds.append(snapshot_id), verbose=False)
    assert worlds == []


def _logged_state(state) -> dict:
    logged = asdict(state)
    logged["facts"] = sorted(logged["facts"])
    logged["player_effects"] = []
    return logged


def _write_real_night(report_dir, logs_dir, steps):
    """One recorded real night: its run record, its decisions and its step log."""
    report_dir.mkdir()
    logs_dir.mkdir()
    (report_dir / "run_real_0.json").write_text(json.dumps({"seed": 0, "run_id": "run-0"}), encoding="utf-8")
    decision = {"chosen": "trade_burst_v1", "steps": 6,
                "assessments": [{"option_id": "trade_burst_v1", "mean_option_steps": 4.0}]}
    night = {"decisions": [decision, {"chosen": "protected_wait", "steps": 5, "assessments": []}]}
    (report_dir / "night_real_0.json").write_text(json.dumps(night), encoding="utf-8")
    lines = []
    for action, accepted, before, after in steps:
        lines.append(json.dumps({"action": action, "accepted": accepted, "action_ticks": 140,
                                 "state_before": _logged_state(before), "state_after": _logged_state(after)}))
    (logs_dir / "run-0.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _real_steps():
    start = dusk_state()
    bought = start.copy()
    bought.emeralds -= start.book_price
    bought.books += 1
    return [
        ("buy_book", True, start, bought),
        ("cure_villager", False, start, start),
        ("wait", True, start, start),
    ]


def test_the_gap_report_compares_real_steps_and_option_runs_with_the_simulator(tmp_path):
    _write_real_night(tmp_path / "out", tmp_path / "logs", _real_steps())

    out = real_nights.measure_gaps(tmp_path / "out", tmp_path / "logs", sim_seeds=3, verbose=False)
    report = out["report"]

    assert set(report["actions"]) == {"buy_book", "cure_villager", "wait"}
    cure = report["actions"]["cure_villager"]
    assert (cure["real_refused"], cure["sim_refused"], cure["mean_change"]) == (1, 0, {})
    buy = report["actions"]["buy_book"]
    assert (buy["real_refused"], buy["sim_refused"]) == (0, 0)
    assert buy["steps"] == 1 and buy["mean_real_ticks"] == 140.0
    assert 0.0 <= buy["location_agreement"] <= 1.0
    assert set(buy["mean_change"]) == set(real_nights.GAP_FIELDS)
    assert buy["mean_change"]["books"]["real"] == 1.0
    assert all(np.isfinite([c["real"], c["simulated"]]).all() for c in buy["mean_change"].values())
    assert report["options"] == {"trade_burst_v1": {"runs": 1, "mean_real_steps": 6.0, "mean_predicted_steps": 4.0}}
    assert "buy_book" in out["report_md"].read_text(encoding="utf-8")

    again = real_nights.measure_gaps(tmp_path / "out", tmp_path / "logs", sim_seeds=3, verbose=False)
    assert again["report"] == report


def test_the_gap_report_counts_a_simulator_refusal_and_surfaces_other_errors(tmp_path):
    start = dusk_state()
    _write_real_night(tmp_path / "out", tmp_path / "logs", [("deliver", True, start, start)])
    report = real_nights.measure_gaps(tmp_path / "out", tmp_path / "logs", sim_seeds=2, verbose=False)["report"]
    assert (report["actions"]["deliver"]["real_refused"], report["actions"]["deliver"]["sim_refused"]) == (0, 1)

    _write_real_night(tmp_path / "out2", tmp_path / "logs2", [("fly", True, start, start)])
    with pytest.raises(ValueError, match="Unknown village action"):
        real_nights.measure_gaps(tmp_path / "out2", tmp_path / "logs2", sim_seeds=2, verbose=False)


def test_the_gap_report_needs_real_nights_and_their_step_logs(tmp_path):
    with pytest.raises(ValueError, match="no real nights"):
        real_nights.measure_gaps(tmp_path, tmp_path, verbose=False)
    _write_real_night(tmp_path / "out", tmp_path / "logs", [])
    with pytest.raises(ValueError, match="empty"):
        real_nights.measure_gaps(tmp_path / "out", tmp_path / "logs", verbose=False)


@pytest.mark.parametrize("kwargs", [{"nights": 0}, {"first_seed": -1}])
def test_bad_night_counts_and_seeds_are_rejected(tmp_path, kwargs):
    with pytest.raises(ValueError):
        real_nights.run_real_nights(report_dir=tmp_path, verbose=False, **kwargs)


class _AlternatingRegions:
    """MDN stand-in whose region alternates between a narrow and a wide band, recording each one served."""

    def __init__(self):
        self.calls = 0
        self.served = {}

    def __call__(self, state):
        from village_sim.night import partition_context

        weights = scenario_weights(state)
        region = np.minimum(1.0, weights + (0.05 if self.calls % 2 == 0 else 0.15))
        self.calls += 1
        self.served.setdefault(tuple(partition_context(state)), []).append(region)
        return WeightView(source="mdn", weights=weights, support_values=region,
                          alpha=50.0 * weights, context=np.zeros(3))


def _run_with_store(tmp_path, store_file, nights, model, monkeypatch, fail_on_step=False):
    monkeypatch.setattr(real_nights, "load_weight_model", lambda path: (model, None))
    return real_nights.run_real_nights(
        nights=nights, report_dir=tmp_path, model_seeds=3, weight_store=store_file, verbose=False,
        make_world=lambda snapshot_id: _FakeServerWorld(snapshot_id, fail_on_step=fail_on_step),
    )


def test_real_nights_grow_each_situations_region_and_record_the_store(tmp_path, monkeypatch):
    import hashlib

    from utils.weight_set_store import WeightSetStore

    store_file = tmp_path / "real_store.json"
    model = _AlternatingRegions()
    _run_with_store(tmp_path, store_file, 1, model, monkeypatch)
    after_first = hashlib.sha256(store_file.read_bytes()).hexdigest()
    out = _run_with_store(tmp_path, store_file, 2, model, monkeypatch)

    records = out["report"]["nights"]
    assert [r["weight_store"] for r in records] == [str(store_file)] * 2
    assert records[0]["weight_store_sha256_before"] is None
    assert records[1]["weight_store_sha256_before"] == after_first
    stored = WeightSetStore.load(store_file)
    assert len(model.served) > 0
    for context, regions in model.served.items():
        assert np.allclose(stored.get_support_values(np.asarray(context)), np.max(regions, axis=0), atol=1e-7)
    assert "regions growing in" in out["report_md"].read_text(encoding="utf-8")


def test_without_a_store_real_nights_record_none(tmp_path, region_weights):
    records = _run(tmp_path, [])["report"]["nights"]
    assert all(r["weight_store"] is None and r["weight_store_sha256_before"] is None for r in records)


def test_a_resumed_run_refuses_another_weight_store(tmp_path, monkeypatch):
    _run_with_store(tmp_path, tmp_path / "a.json", 1, _AlternatingRegions(), monkeypatch)
    with pytest.raises(ValueError, match="use another report directory"):
        _run_with_store(tmp_path, tmp_path / "b.json", 1, _AlternatingRegions(), monkeypatch)


def test_each_night_records_the_store_it_left_and_a_resume_continues_from_it(tmp_path, monkeypatch):
    import hashlib

    store_file = tmp_path / "real_store.json"
    _run_with_store(tmp_path, store_file, 1, _AlternatingRegions(), monkeypatch)
    first = json.loads((tmp_path / "run_real_0.json").read_text(encoding="utf-8"))
    assert first["weight_store_sha256_after"] == hashlib.sha256(store_file.read_bytes()).hexdigest()
    records = _run_with_store(tmp_path, store_file, 2, _AlternatingRegions(), monkeypatch)["report"]["nights"]
    assert records[1]["weight_store_sha256_before"] == first["weight_store_sha256_after"]


def test_a_resumed_run_refuses_a_store_changed_since_the_last_finished_night(tmp_path, monkeypatch):
    store_file = tmp_path / "real_store.json"
    _run_with_store(tmp_path, store_file, 1, _AlternatingRegions(), monkeypatch)
    store_file.write_bytes(store_file.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed since night 0 finished"):
        _run_with_store(tmp_path, store_file, 2, _AlternatingRegions(), monkeypatch)
    assert not (tmp_path / "run_real_1.json").exists()


def test_a_failed_night_leaves_the_weight_store_as_it_was(tmp_path, monkeypatch):
    store_file = tmp_path / "real_store.json"
    _run_with_store(tmp_path, store_file, 1, _AlternatingRegions(), monkeypatch)
    before = store_file.read_bytes()
    with pytest.raises(RuntimeError, match="sidecar link failed"):
        _run_with_store(tmp_path, store_file, 2, _AlternatingRegions(), monkeypatch, fail_on_step=True)
    assert store_file.read_bytes() == before
    assert not (tmp_path / "run_real_1.json").exists()
