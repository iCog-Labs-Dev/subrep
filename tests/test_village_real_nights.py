from __future__ import annotations

import json

import pytest

import demo.run_village_real_nights as real_nights
from village_sim.env import VillageEnv
from village_sim.state import dusk_state
from village_sim.weights import ScenarioWeights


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
    markdown = out["report_md"].read_text(encoding="utf-8")
    assert "run-0" in markdown and "### Night 1" in markdown and "Ungated pick" in markdown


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


@pytest.mark.parametrize("kwargs", [{"nights": 0}, {"first_seed": -1}])
def test_bad_night_counts_and_seeds_are_rejected(tmp_path, kwargs):
    with pytest.raises(ValueError):
        real_nights.run_real_nights(report_dir=tmp_path, verbose=False, **kwargs)
