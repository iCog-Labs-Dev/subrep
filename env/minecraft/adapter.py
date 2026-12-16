from __future__ import annotations

import os
import uuid

from village_sim.env import ACTIONS
from village_sim.mission import VillageMission, VillageModelParams
from village_sim.motives import MOTIVE_NAMES, phi
from village_sim.state import TASK_DELIVERED, TASK_FAILED

from env.minecraft import digest
from env.minecraft.observation import StateTracker, build_start_state
from env.minecraft.reset_manager import ResetManager
from env.minecraft.sidecar_client import SidecarClient
from env.minecraft.step_log import StepLogger
from env.minecraft.telemetry import validate_action_result, validate_observation

# Start kit items the setup plugin gives that a reset must find on the bot.
START_KIT_ITEMS = ("splash_potion", "bow", "arrow", "stick", "oak_fence_gate", "carved_pumpkin")


class MinecraftVillageEnv:
    def __init__(
        self,
        seed=None,
        mission=None,
        params=None,
        sidecar=None,
        reset_manager=None,
        run_id=None,
        snapshot_id=None,
    ):
        self.mission = mission or VillageMission()
        self.params = params or VillageModelParams()
        self.sidecar = sidecar or SidecarClient(token=os.environ.get("SUBREP_BOT_TOKEN", ""))
        self.reset_manager = reset_manager or ResetManager()
        self.run_id = run_id or str(uuid.uuid4())
        self._msg_counter = 0
        self.snapshot_id = snapshot_id or "dusk_v2"
        self._step_logger = StepLogger(self.run_id)
        self.state = None
        self._tracker = None
        self._step = 0
        self._terminated = False
        self._world_tick = self.mission.dusk_tick
        self._reset_done = False
        self.seed = seed

    @property
    def metadata(self):
        return {
            "environment_id": "minecraft_village_v1",
            "mission_id": self.mission.mission_id,
            "motive_names": list(MOTIVE_NAMES),
            "motive_schema_version": "2.0",
            "payoff_schema_version": "2.0",
            "observation_schema_version": "2.0",
            "action_schema_version": "2.0",
        }

    def _link_failure(self, error):
        try:
            self.sidecar.emergency_stop()
        except RuntimeError:
            pass
        self._terminated = True
        raise RuntimeError("Minecraft sidecar link failed: {}".format(error)) from error

    def _next_message_id(self, kind):
        self._msg_counter += 1
        return "{}-{}-{}".format(self.run_id, kind, self._msg_counter)


    def _observe(self):
        message_id = self._next_message_id("observe")
        try:
            observation = self.sidecar.observe(
                message_id=message_id,
                snapshot_id=self.snapshot_id,
                world_tick=self._world_tick,
            )
            self._validate_envelope(
                observation, message_id, self.snapshot_id, self._world_tick
            )
            return validate_observation(observation)
        except (RuntimeError, TimeoutError, ValueError, TypeError) as error:
            self._link_failure(error)

    def reset(self, seed=None, options=None):
        if isinstance(options, dict) and "state" in options:
            raise ValueError("Minecraft adapter does not accept state injection")
        if options is not None and not isinstance(options, dict):
            raise ValueError("options must be a dict")
        self._reset_done = False
        self.state = None
        self._tracker = None
        options = options or {}
        self.snapshot_id = options.get("snapshot_id", self.snapshot_id)
        if self.snapshot_id is None:
            self.snapshot_id = "dusk_v2"
        self.seed = seed
        self._world_tick = self.mission.dusk_tick
        try:
            self.reset_manager.reset(snapshot_id=self.snapshot_id)
            status = self.sidecar.status()
            if not status.get("spawned") or status.get("token_expires_at") is None:
                raise RuntimeError("Minecraft bot is not spawned or token is expired")
            bot_observation = self._observe()
            held = {entry["id"].split(":", 1)[-1] for entry in bot_observation["inventory"] if entry["count"] > 0}
            missing = [item for item in START_KIT_ITEMS if item not in held]
            if missing:
                raise RuntimeError("the bot is missing start kit items: {}".format(", ".join(missing)))
            raw_observation = digest.observe(self.reset_manager)
            digest_payload = digest._digest_payload(
                raw_observation, bot_observation
            )
            start = build_start_state(digest_payload, bot_observation, self.mission)
            zombie = digest_payload.get("zombie", {})
            zombie_uuid = (
                zombie.get("uuid")
                if isinstance(zombie, dict) and zombie.get("present")
                else None
            )
            world_seed = self.reset_manager.query_world_seed()
            world_digest = digest.digest_for(raw_observation, bot_observation)
            # The clock stays frozen until the first action, so the first
            # decision acts on the very state it was certified on.
            self._world_tick = self.reset_manager.query_game_tick()
            start.world_tick = self._world_tick
        except (RuntimeError, ValueError, TypeError, TimeoutError) as error:
            try:
                self.reset_manager.stop()
            except (RuntimeError, TimeoutError, OSError) as cleanup_error:
                error = RuntimeError(
                    "{}; reset cleanup failed: {}".format(error, cleanup_error)
                )
            self._link_failure(error)
        self._tracker = StateTracker(
            start,
            self.mission,
            zombie_uuid=zombie_uuid,
        )
        self.state = start.copy()
        self._step = 0
        self._terminated = False
        self._reset_done = True
        return self.state.copy(), {
            "snapshot_id": self.snapshot_id,
            "run_id": self.run_id,
            "digest": world_digest,
            "seed": world_seed,
            "requested_seed": seed,
        }

    def _validate(self, action):
        if self.state is None or self._tracker is None:
            raise ValueError("reset() must be called before step()")
        if not isinstance(action, str) or action not in ACTIONS:
            raise ValueError("Unknown village action: {!r}".format(action))
        if self._terminated:
            raise ValueError("The night is over; reset() before stepping again")
        s = self._tracker.state
        if s.night_over(self.mission):
            raise ValueError("The night is over; reset() before stepping again")
        in_village = s.location in ("hall", "perimeter")
        requirements = {
            "move_hall": s.location == "perimeter",
            "move_perimeter": s.location == "hall",
            "walk_route": s.location in ("hall", "route"),
            "sprint_route": (
                s.location in ("hall", "route") and s.player_food > 6.0
            ),
            "deliver": s.location == "settlement" and s.books > 0,
            "return_route": s.location in ("route", "settlement"),
            "craft_torches": s.charcoal + s.coal > 0,
            "place_torch": s.location == "perimeter" and s.torches > 0,
            "build_gate": s.location == "perimeter" and s.wall_fraction < 1.0,
            "build_golem": (
                in_village and s.iron_blocks >= 4 and s.pumpkins > 0
            ),
            "buy_book": (
                s.location == "hall"
                and s.can_trade(self.mission)
                and s.emeralds >= s.book_price
            ),
            "cheap_trade": (
                s.location == "hall" and s.can_trade(self.mission) and s.emeralds >= 1
            ),
            "cure_villager": (
                s.location == "hall"
                and s.zombie_villagers > 0
                and s.cure_kits > 0
                and s.cure_ticks_left == 0
            ),
            "set_trade_hotkeys": not s.fast_trading,
            "shoot": s.location == "perimeter" and s.threats > 0 and s.arrows > 0,
            "eat": s.food_items > 0 and s.player_food < 20.0,
        }
        if not requirements.get(action, True):
            raise ValueError("Cannot {}: precondition is unmet".format(action))

    def _freeze_and_query_tick(self):
        """Stop the game clock, then read the tick it actually stopped on."""
        self.reset_manager.send_command("tick freeze")
        tick = self.reset_manager.query_game_tick()
        self._world_tick = tick
        self._tracker.set_world_tick(tick)
        return tick

    def _observe_frozen_tick(self):
        """Take both observations while the game clock is stopped."""
        raw_observation = digest.observe(self.reset_manager)
        fresh = self._observe()
        digest_payload = digest._digest_payload(raw_observation, fresh)
        tick = digest_payload["tick"]
        if tick != self._world_tick:
            raise RuntimeError(
                "game tick advanced during frozen observation: "
                "expected {}, got {}".format(self._world_tick, tick)
            )
        self._world_tick = tick
        self._tracker.update_from_observation(fresh, tick, digest_payload)
        return digest_payload

    def step(self, action):
        self._validate(action)
        try:
            tick_before = self._freeze_and_query_tick()
        except (RuntimeError, TimeoutError, ValueError) as error:
            self._link_failure(error)
        self._validate(action)
        state_before = self._tracker.state
        state_before.world_tick = tick_before
        message_id = self._next_message_id("act")
        try:
            # The action must run against a live game clock.  Freeze again
            # immediately afterwards so observation latency cannot consume
            # part of the next step's tick budget.
            self.reset_manager.send_command("tick unfreeze")
            result = self.sidecar.act(
                action,
                message_id=message_id,
                snapshot_id=self.snapshot_id,
                world_tick=tick_before,
            )
        except RuntimeError as error:
            self._link_failure(error)
        if not isinstance(result, dict):
            self._link_failure(ValueError("sidecar action result is not a dict"))
        try:
            self._validate_envelope(
                result, message_id, self.snapshot_id, tick_before
            )
            result = validate_action_result(result)
        except ValueError as error:
            self._link_failure(error)
        if result.get("status") == "error":
            accepted = False
            refusal = result.get("reason")
        else:
            tracker_result = result
            if "book_price" in result and "price" not in result:
                tracker_result = dict(result, price=result["book_price"])
            self._tracker.apply_action(action, True, tracker_result)
            accepted = True
            refusal = None
        try:
            self._freeze_and_query_tick()
            self._observe_frozen_tick()
        except (RuntimeError, TimeoutError, ValueError) as error:
            self._link_failure(error)
        # Judge delivery/failure at the action's own tick, before the rest
        # of the step is allowed to advance toward sunrise.
        payoff = self._settle_task_status()
        target_tick = tick_before + self.mission.ticks_per_step
        try:
            # The clock is already frozen after the action observation.  Use
            # the server's own /tick step command for the unused part of the
            # budget so the step ends on the target tick, not several ticks
            # later due to command/query latency.
            remaining = target_tick - self._world_tick
            if remaining > 0:
                self.reset_manager.step_game_ticks(remaining)
            final_tick = self._freeze_and_query_tick()
            self._observe_frozen_tick()
        except (RuntimeError, TimeoutError, ValueError) as error:
            self._link_failure(error)
        self._world_tick = final_tick
        self._tracker.set_world_tick(final_tick)
        self._step += 1
        self.state = self._tracker.state
        payoff += self._settle_task_status()
        self.state = self._tracker.state
        terminated = self.state.night_over(self.mission)
        self._terminated = terminated
        info = {
            "tick_before": tick_before,
            "tick_after": self._world_tick,
            "action_ticks": self._world_tick - tick_before,
            "run_id": self.run_id,
            "accepted": accepted,
            "refusal": refusal,
            "events": self._observed_events(state_before, self.state),
            "task_payoff": payoff,
            "task_reward": payoff,
            "raid_active": self.state.raid_active,
        }
        self._step_logger.log_step(
            run_id=self.run_id,
            snapshot_id=self.snapshot_id,
            step=self._step - 1,
            tick_before=tick_before,
            tick_after=self._world_tick,
            action=action,
            accepted=accepted,
            refusal=refusal,
            action_ticks=self._world_tick - tick_before,
            finished=terminated,
            state_before=state_before,
            state_after=self.state,
            task_payoff=payoff,
            events=info["events"],
        )
        return self.state.copy(), phi(self.state, self.mission, self.params), terminated, False, info

    def _settle_task_status(self):
        state = self._tracker.state
        if (
            state.task_status == "open"
            and state.books_delivered * self.mission.book_value >= self.mission.contract_value
            and state.contract_valid
            and self._world_tick < self.mission.sunrise_tick
        ):
            self._tracker.set_task_status(TASK_DELIVERED)
            return 1.0
        elif (
            state.task_status == "open"
            and (
                state.player_health <= 0
                or not state.contract_valid
                or self._world_tick >= self.mission.sunrise_tick
            )
        ):
            self._tracker.set_task_status(TASK_FAILED)
            return -1.0
        return 0.0

    @staticmethod
    def _validate_envelope(response, message_id, snapshot_id, world_tick):
        if not isinstance(response, dict):
            raise ValueError("sidecar response must be a dict")
        expected = {
            "message_id": message_id,
            "snapshot_id": snapshot_id,
            "world_tick": world_tick,
        }
        for key, value in expected.items():
            if response.get(key) != value:
                raise ValueError(
                    "sidecar response {} does not match request".format(key)
                )

    @staticmethod
    def _observed_events(before, after):
        events = []
        if after.books > before.books and after.emeralds < before.emeralds:
            events.append("book_bought")
        if after.books_delivered > before.books_delivered:
            events.append("books_delivered")
        if after.golems > before.golems:
            events.append("iron_golem_spawned")
        if after.cured_villagers > before.cured_villagers:
            events.append("zombie_villager_converted")
        elif after.zombie_villagers < before.zombie_villagers:
            # Despawned or killed: a missing zombie villager is not a cure.
            events.append("zombie_villager_lost")
        if after.wall_fraction > before.wall_fraction:
            events.append("wall_gap_closed")
        if after.lit_fraction > before.lit_fraction:
            events.append("light_level_increased")
        if after.villager_health != before.villager_health:
            events.append("villager_health_changed")
        if after.hostiles != before.hostiles or after.raiders != before.raiders:
            events.append("threat_count_changed")
        if after.player_health < before.player_health:
            events.append("player_damaged")
        return events

    def close(self):
        if self._reset_done:
            try:
                self.reset_manager.stop()
            finally:
                self.state = None
                self._reset_done = False
        else:
            self.state = None
