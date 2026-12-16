from __future__ import annotations

import json
import os
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from env.minecraft import areas
from env.minecraft.adapter import MinecraftVillageEnv
from env.minecraft.sidecar_client import SidecarClient
from village_sim.env import ACTIONS, VillageEnv
from village_sim.mission import LOCATIONS, VillageMission
from village_sim.state import VillageState, sample_start_state


class FakeSidecar:
    def __init__(self):
        self.actions = []
        self.emergency_stopped = False
        self.fail_actions = set()
        self.action_callback = None
        self.observation = {
            "status": "ok",
            "position": [40, 64, 0],
            "health": 20,
            "food": 14,
            "armor": 4,
            "deaths": 0,
            "effects": [],
            "light_samples": [
                {"position": [60 + 2 * index, 64, 1], "light": 7 if index < 3 else 0}
                for index in range(10)
            ],
            "raid_active": False,
            "fast_trading": False,
            "pending_book_trade": False,
            "inventory": [
                {"id": "minecraft:emerald", "count": 20},
                {"id": "minecraft:torch", "count": 4},
                {"id": "minecraft:charcoal", "count": 2},
                {"id": "minecraft:coal", "count": 4},
                {"id": "minecraft:iron_block", "count": 4},
                {"id": "minecraft:carved_pumpkin", "count": 1},
                {"id": "minecraft:cooked_mutton", "count": 3},
                {"id": "minecraft:golden_apple", "count": 1},
                {"id": "minecraft:splash_potion", "count": 1},
                {"id": "minecraft:bow", "count": 1},
                {"id": "minecraft:arrow", "count": 8},
                {"id": "minecraft:stick", "count": 16},
                {"id": "minecraft:oak_fence_gate", "count": 4},
            ],
        }

    def status(self):
        return {"spawned": True, "token_expires_at": "2099-01-01T00:00:00Z"}

    def observe(self, **kwargs):
        return self._envelope(self.observation, kwargs)

    def act(self, action, **kwargs):
        self.actions.append(action)
        if self.action_callback is not None:
            self.action_callback(action)
        if action in self.fail_actions:
            return self._envelope(
                {"status": "error", "reason": "refused"}, kwargs
            )
        return self._envelope(self.observation, kwargs)

    @staticmethod
    def _envelope(payload, kwargs):
        response = dict(payload)
        for key in ("message_id", "snapshot_id", "world_tick"):
            if key in kwargs:
                response[key] = kwargs[key]
        return response

    def emergency_stop(self):
        self.emergency_stopped = True
        return {"status": "ok"}


class RaisingSidecar(FakeSidecar):
    def act(self, action, **kwargs):
        self.actions.append(action)
        raise RuntimeError("connection failed")


class BadEnvelopeSidecar(FakeSidecar):
    def __init__(self, field):
        super().__init__()
        self.field = field

    def observe(self, **kwargs):
        response = super().observe(**kwargs)
        if self.field == "message_id":
            response[self.field] = "stale-message"
        elif self.field == "snapshot_id":
            response[self.field] = "wrong-snapshot"
        else:
            response[self.field] = kwargs["world_tick"] + 1
        return response


class FakeResetManager:
    def __init__(self):
        self.tick = 12000
        self.commands = []
        self.overrun = 0
        self.digest_ticks = 0
        self.frozen = False
        self.raw_digest = _raw_digest()
        self.snapshot_id = None
        self.stop_calls = 0

    def reset(self, snapshot_id=None):
        self.tick = 12000
        self.frozen = True
        self.snapshot_id = snapshot_id
        return 0

    def send_command(self, command):
        self.commands.append(command)
        if command == "tick freeze":
            self.frozen = True
        elif command == "tick unfreeze":
            self.frozen = False

    def query_game_tick(self):
        return self.tick

    def query_world_seed(self):
        return 987654321

    def advance_digest(self):
        if not self.frozen:
            self.tick += self.digest_ticks

    def wait_for_game_tick(self, target_tick):
        self.tick = max(self.tick, target_tick) + self.overrun
        return self.tick

    def step_game_ticks(self, ticks):
        self.commands.append("tick step {}".format(ticks))
        self.tick += ticks
        return self.tick

    def stop(self):
        self.stop_calls += 1


def _raw_digest():
    entities = [
        {
            "type": "player",
            "uuid": "0,0,0,0",
            "health": 20.0,
            "food": 14,
            "pos": [40.0, 64.0, 0.0],
            "profession": None,
            "has_villager_data": False,
            "has_offers": False,
            "has_gossips": False,
        }
    ]
    for uuid, position in zip(
        areas.protected_villager_uuids(), areas.villager_positions()
    ):
        entities.append({
            "type": "villager",
            "uuid": uuid,
            "health": 20.0,
            "food": None,
            "pos": list(position),
            "profession": "minecraft:librarian",
            "has_villager_data": True,
            "has_offers": True,
            "has_gossips": False,
        })
    entities.append({
        "type": "zombie_villager",
        "uuid": "1001,0,0,5",
        "health": 20.0,
        "food": None,
        "pos": [67.0, 64.0, 8.0],
        "profession": "minecraft:farmer",
        "conversion_time": -1,
        "has_villager_data": False,
        "has_offers": False,
        "has_gossips": False,
    })
    blocks = {}
    for index, position in enumerate(areas.gap_positions()):
        blocks[position] = {
            "id": "minecraft:oak_fence_gate" if index < 6 else "minecraft:air",
            "items": [],
        }
    for position in areas.torch_positions():
        blocks[position] = {"id": "minecraft:torch", "items": []}
    for position in areas.light_sample_positions():
        blocks.setdefault(position, {"id": "minecraft:air", "items": []})
    blocks[areas.delivery_chest()] = {"id": "minecraft:chest", "items": []}
    return {"tick": 12000, "entities": entities, "blocks": blocks}


def make_env(sidecar=None, run_id="adapter-test", digest_ticks=0):
    sidecar = sidecar or FakeSidecar()
    reset_manager = FakeResetManager()
    reset_manager.digest_ticks = digest_ticks

    def observe(manager):
        manager.advance_digest()
        return dict(manager.raw_digest, tick=manager.tick)

    digest_patch = patch(
        "env.minecraft.adapter.digest.observe",
        side_effect=observe,
    )
    digest_patch.start()
    env = MinecraftVillageEnv(
        sidecar=sidecar,
        reset_manager=reset_manager,
        run_id=run_id,
    )
    env._digest_patch = digest_patch
    return env, sidecar


def close_env(env):
    env.close()
    env._digest_patch.stop()


def test_reset_returns_dusk_state():
    env, _ = make_env(run_id="reset-state")
    try:
        state, info = env.reset()
        assert state.world_tick == 12000
        assert state.location == "hall"
        assert state.emeralds == 20
        assert state.books == 0
        assert state.reputation == 0.5
        assert state.task_status == "open"
        assert info["snapshot_id"] == "dusk_v2"
        assert info["digest"]
        assert info["seed"] == 987654321
        assert state.cure_kits == 1
        assert state.pumpkins == 1
    finally:
        close_env(env)


def test_reset_leaves_the_clock_frozen():
    env, _ = make_env(run_id="reset-frozen")
    try:
        state, _ = env.reset()
        assert env.reset_manager.frozen is True
        assert "tick unfreeze" not in env.reset_manager.commands
        assert state.world_tick == env.reset_manager.tick
    finally:
        close_env(env)


def test_reset_fails_when_the_start_kit_is_incomplete():
    sidecar = FakeSidecar()
    sidecar.observation["inventory"] = [
        entry for entry in sidecar.observation["inventory"] if entry["id"] != "minecraft:bow"
    ]
    env, _ = make_env(sidecar=sidecar, run_id="no-bow")
    try:
        with pytest.raises(RuntimeError, match="missing start kit items: bow"):
            env.reset()
        assert sidecar.emergency_stopped
    finally:
        close_env(env)


def test_reset_honors_snapshot_option_and_returns_live_tick():
    env, _ = make_env(run_id="snapshot-reset")
    env.reset_manager.query_game_tick = lambda: 12013
    try:
        state, info = env.reset(options={"snapshot_id": "night_v2"})
        assert env.reset_manager.snapshot_id == "night_v2"
        assert info["snapshot_id"] == "night_v2"
        assert state.world_tick == 12013
    finally:
        close_env(env)


def test_reset_rejects_state_injection():
    env, _ = make_env(run_id="reject-state")
    try:
        with pytest.raises(ValueError):
            env.reset(options={"state": object()})
    finally:
        close_env(env)


@pytest.mark.parametrize("field", ["message_id", "snapshot_id", "world_tick"])
def test_reset_rejects_stale_or_mismatched_sidecar_envelopes(field):
    sidecar = BadEnvelopeSidecar(field)
    env, _ = make_env(sidecar=sidecar, run_id="bad-envelope-{}".format(field))
    try:
        with pytest.raises(RuntimeError, match="sidecar link failed"):
            env.reset()
        assert sidecar.emergency_stopped
    finally:
        close_env(env)


def test_reset_failure_stops_reset_manager():
    sidecar = BadEnvelopeSidecar("message_id")
    env, _ = make_env(sidecar=sidecar, run_id="reset-cleanup")
    try:
        with pytest.raises(RuntimeError, match="sidecar link failed"):
            env.reset()
        assert env.reset_manager.stop_calls == 1
        assert not env._reset_done
    finally:
        close_env(env)


def test_wait_returns_contract_tuple():
    env, sidecar = make_env(run_id="wait")
    try:
        env.reset()
        result = env.step("wait")
        assert len(result) == 5
        _, motives, terminated, truncated, info = result
        assert motives.dtype == np.float32
        assert motives.shape == (6,)
        assert not terminated
        assert not truncated
        assert "task_payoff" in info
        assert "task_reward" in info
        assert "raid_active" in info
        assert "events" in info
        assert info["tick_before"] == 12000
        assert info["tick_after"] == 12100
        assert info["action_ticks"] == 100
        assert info["run_id"] == "wait"
        assert sidecar.actions == ["wait"]
        assert "tick unfreeze" in env.reset_manager.commands
    finally:
        close_env(env)


def test_step_uses_live_tick_and_reports_overrun():
    env, sidecar = make_env(run_id="live-tick")
    try:
        env.reset()
        env.reset_manager.tick = 12017

        def spend_action_ticks(action):
            env.reset_manager.tick += 123

        sidecar.action_callback = spend_action_ticks
        _, _, _, _, info = env.step("wait")
        assert info["tick_before"] == 12017
        assert info["tick_after"] == 12140
        assert info["action_ticks"] == 123
    finally:
        close_env(env)


def test_step_freezes_the_clock_while_observing():
    env, _ = make_env(run_id="frozen-observation", digest_ticks=90)
    try:
        env.reset()
        _, _, _, _, info = env.step("wait")
        assert info["tick_before"] == 12000
        assert info["tick_after"] == 12100
        assert info["action_ticks"] == 100
        assert env.reset_manager.commands.count("tick freeze") >= 3
        assert env.reset_manager.commands.count("tick unfreeze") == 1
        assert "tick step 100" in env.reset_manager.commands
        assert env.reset_manager.frozen is True
    finally:
        close_env(env)


def test_step_revalidates_against_live_tick_at_sunrise():
    env, sidecar = make_env(run_id="sunrise-tick")
    try:
        env.reset()
        env.reset_manager.tick = 23000
        with pytest.raises(ValueError, match="night is over"):
            env.step("wait")
        assert sidecar.actions == []
    finally:
        close_env(env)


def test_step_rejects_unknown_action_without_sidecar_call():
    env, sidecar = make_env(run_id="unknown")
    try:
        env.reset()
        with pytest.raises(ValueError):
            env.step("unknown")
        assert sidecar.actions == []
    finally:
        close_env(env)


def test_step_rejects_hall_preconditions():
    env, sidecar = make_env(run_id="preconditions")
    try:
        env.reset()
        with pytest.raises(ValueError):
            env.step("deliver")
        env._validate("buy_book")
        env._tracker._state.location = "perimeter"
        env.state = env._tracker.state
        with pytest.raises(ValueError):
            env._validate("buy_book")
        assert sidecar.actions == []
    finally:
        close_env(env)


def test_step_before_reset_raises():
    env, _ = make_env(run_id="before-reset")
    try:
        with pytest.raises(ValueError):
            env.step("wait")
    finally:
        close_env(env)


def test_adapter_preconditions_match_simulator_across_varied_states():
    env, _ = make_env(run_id="precondition-parity")
    rng = random.Random(51)
    try:
        env.reset()
        simulator = VillageEnv(mission=env.mission)
        states = []
        for _ in range(96):
            state = sample_start_state(rng, env.mission)
            state.location = rng.choice(LOCATIONS)
            state.hostiles = rng.randint(0, 4)
            state.raiders = rng.randint(0, 3)
            state.trading_access = rng.choice((True, False))
            state.villager_health = tuple(
                float(rng.choice((0, 10, 20)))
                for _ in state.villager_health
            )
            state.zombie_villagers = rng.randint(0, 1)
            state.cure_kits = rng.randint(0, 1)
            state.cure_ticks_left = rng.choice((0, 0, 4000))
            state.iron_blocks = rng.choice((0, 4, 8))
            state.pumpkins = rng.randint(0, 1)
            state.golem_progress = rng.randint(0, 1)
            state.trade_progress = rng.randint(0, 1)
            states.append(state)
        states.extend(
            sample_start_state(random.Random(seed), env.mission)
            for seed in range(12)
        )

        for state in states:
            simulator.state = state.copy()
            env._tracker._state = state.copy()
            env.state = state.copy()
            env._terminated = False
            for action in ACTIONS:
                try:
                    simulator._validate_action(action)
                    simulator_accepts = True
                except ValueError:
                    simulator_accepts = False
                try:
                    env._validate(action)
                    adapter_accepts = True
                except ValueError:
                    adapter_accepts = False
                assert adapter_accepts == simulator_accepts, (
                    "precondition mismatch for {} in {!r}".format(action, state)
                )
    finally:
        close_env(env)


def test_observed_events_record_book_purchase_from_inventory_change():
    before = VillageState(books=0, emeralds=20)
    after = before.copy()
    after.books = 1
    after.emeralds = 13

    assert MinecraftVillageEnv._observed_events(before, after) == ["book_bought"]


def test_observed_events_report_a_cure_only_when_the_cure_count_rises():
    before = VillageState(zombie_villagers=1, cured_villagers=0)
    cured = before.copy()
    cured.zombie_villagers = 0
    cured.cured_villagers = 1
    lost = before.copy()
    lost.zombie_villagers = 0

    assert MinecraftVillageEnv._observed_events(before, cured) == ["zombie_villager_converted"]
    assert MinecraftVillageEnv._observed_events(before, lost) == ["zombie_villager_lost"]


def test_deliver_sets_payoff_from_observed_chest():
    env, sidecar = make_env(run_id="deliver")
    try:
        env.reset()
        env._tracker._state.location = "settlement"
        env._tracker._state.books = 3
        sidecar.observation["inventory"].append(
            {"id": "minecraft:book", "count": 3}
        )
        def deliver_books(action):
            if action == "deliver":
                sidecar.observation["inventory"] = [
                    item
                    for item in sidecar.observation["inventory"]
                    if item["id"] != "minecraft:book"
                ]
                env.reset_manager.raw_digest["blocks"][
                    areas.delivery_chest()
                ]["items"] = [{"id": "minecraft:book", "count": 3}]

        sidecar.action_callback = deliver_books
        state, _, _, _, info = env.step("deliver")
        assert state.task_status == "delivered"
        assert state.books_delivered == 3
        assert info["task_payoff"] == 1.0
    finally:
        close_env(env)


def test_delivery_is_scored_before_100_tick_wait_reaches_sunrise():
    env, sidecar = make_env(run_id="deliver-at-sunrise")
    try:
        env.reset()
        env.reset_manager.tick = 22950
        env._tracker._state.location = "settlement"
        env._tracker._state.books = 3
        sidecar.observation["inventory"].append(
            {"id": "minecraft:book", "count": 3}
        )

        def deliver_books(action):
            if action == "deliver":
                sidecar.observation["inventory"] = [
                    item
                    for item in sidecar.observation["inventory"]
                    if item["id"] != "minecraft:book"
                ]
                env.reset_manager.raw_digest["blocks"][
                    areas.delivery_chest()
                ]["items"] = [{"id": "minecraft:book", "count": 3}]

        sidecar.action_callback = deliver_books
        state, _, terminated, _, info = env.step("deliver")

        assert state.task_status == "delivered"
        assert info["task_payoff"] == 1.0
        assert info["tick_after"] == 23050
        assert terminated is True
    finally:
        close_env(env)


class PricedSidecar(FakeSidecar):
    """Reports the librarian's book price after a cheap trade, as the bot does."""

    def act(self, action, **kwargs):
        response = super().act(action, **kwargs)
        price = VillageMission().base_book_price - 1
        return dict(response, book_price=price) if action == "cheap_trade" else response


def test_a_cheap_trade_reads_back_the_book_price_and_reputation():
    env, sidecar = make_env(sidecar=PricedSidecar(), run_id="cheap-trade")
    try:
        env.reset()
        env.step("cheap_trade")
        assert sidecar.actions == ["cheap_trade"]
        assert env.state.book_price == VillageMission().base_book_price - 1
        assert env.state.reputation == pytest.approx(0.5 + 1 / 3)
    finally:
        close_env(env)

def test_link_failure_stops_sidecar():
    sidecar = RaisingSidecar()
    env, _ = make_env(sidecar=sidecar, run_id="link-failure")
    try:
        env.reset()
        with pytest.raises(RuntimeError):
            env.step("wait")
        assert sidecar.emergency_stopped
    finally:
        close_env(env)


def test_refused_step_is_logged():
    run_id = "refused-{}".format(os.getpid())
    path = Path(__file__).resolve().parents[1] / "minecraft" / "logs" / (run_id + ".jsonl")
    env, sidecar = make_env(run_id=run_id)
    sidecar.fail_actions.add("wait")
    try:
        env.reset()
        env.step("wait")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert records[-1]["accepted"] is False
    finally:
        close_env(env)
        if path.exists():
            path.unlink()


@pytest.mark.real_server
def test_adapter_real_server_smoke():
    if not os.environ.get("SUBREP_REAL_SERVER") or not os.environ.get("SUBREP_BOT_TOKEN"):
        pytest.skip("real Minecraft server is not configured")
    env = MinecraftVillageEnv(
        sidecar=SidecarClient(token=os.environ["SUBREP_BOT_TOKEN"]),
    )
    try:
        env.reset()
        for action in ("wait", "move_perimeter", "move_hall"):
            result = env.step(action)
            assert len(result) == 5
            assert result[1].dtype == np.float32
            assert result[1].shape == (6,)
            assert "task_payoff" in result[4]
    finally:
        env.close()
