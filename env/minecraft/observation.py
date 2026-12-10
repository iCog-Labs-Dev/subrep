from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Tuple

from env.minecraft import areas
from village_sim.mission import VillageMission, VillageModelParams
from village_sim.state import (
    RAID_LOST,
    RAID_NONE,
    RAID_WON,
    TASK_OPEN,
    VillageState,
    dusk_state,
)


@dataclass(frozen=True)
class PlayerEffect:
    effect_id: str
    amplifier: int
    duration_ticks: int


@dataclass
class MinecraftVillageState(VillageState):
    """Minecraft observation state with live player effects."""

    player_effects: Tuple[PlayerEffect, ...] = ()


ITEM_TO_FIELD = {
    "emerald": "emeralds",
    "torch": "torches",
    "charcoal": "charcoal",
    "coal": "coal",
    "iron_block": "iron_blocks",
    "carved_pumpkin": "pumpkins",
    "enchanted_book": "books",
    "book": "books",
    "arrow": "arrows",
    # The mission's food item: 6 hunger each, as VillageMission.food_item_value.
    "cooked_mutton": "food_items",
}
_COUNT_FIELDS = (
    "emeralds",
    "torches",
    "charcoal",
    "coal",
    "iron_blocks",
    "pumpkins",
    "books",
    "food_items",
    "cure_kits",
    "arrows",
)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("{} must be a dict".format(name))
    return value


def _position(value: Any, name: str) -> Tuple[int, int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or any(not isinstance(item, int) or isinstance(item, bool) for item in value)
    ):
        raise ValueError("{} must be a 3-int position".format(name))
    return tuple(value)


def _number(value: Any, name: str, integer: bool = False) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("{} must be numeric".format(name))
    if integer and not isinstance(value, int):
        raise ValueError("{} must be an integer".format(name))
    return value


def inventory_counts(inventory: Any) -> Dict[str, int]:
    if not isinstance(inventory, list):
        raise ValueError("inventory must be a list")
    counts = {field: 0 for field in _COUNT_FIELDS}
    splash_potions = 0
    golden_apples = 0
    for index, entry in enumerate(inventory):
        item = _mapping(entry, "inventory[{}]".format(index))
        if "id" not in item or "count" not in item:
            raise ValueError("inventory[{}] requires id and count".format(index))
        if not isinstance(item["id"], str) or not item["id"]:
            raise ValueError("inventory[{}].id must be a string".format(index))
        count = _number(item["count"], "inventory[{}].count".format(index), True)
        if count < 0:
            raise ValueError("inventory[{}].count must not be negative".format(index))
        item_name = item["id"].split(":", 1)[-1]
        field = ITEM_TO_FIELD.get(item_name)
        if field is not None:
            counts[field] += count
        elif item_name == "splash_potion":
            splash_potions += count
        elif item_name == "golden_apple":
            golden_apples += count
    counts["cure_kits"] = min(splash_potions, golden_apples)
    return counts


def _digest_villagers(payload: Any) -> Dict[str, float]:
    villagers = _mapping(payload, "digest_payload")
    if not isinstance(villagers.get("villagers"), list):
        raise ValueError("digest_payload.villagers must be a list")
    by_uuid = {}
    for index, villager in enumerate(villagers["villagers"]):
        entry = _mapping(villager, "digest_payload.villagers[{}]".format(index))
        if "uuid" not in entry or "health" not in entry:
            raise ValueError(
                "digest_payload.villagers[{}] requires uuid and health".format(index)
            )
        if not isinstance(entry["uuid"], str):
            raise ValueError("villager uuid must be a string")
        by_uuid[entry["uuid"]] = float(
            _number(entry["health"], "villager health")
        )
    return by_uuid


def _bot_values(
    observation: Any,
) -> Tuple[
    float,
    float,
    Tuple[int, int, int],
    Dict[str, int],
    float,
    Tuple[PlayerEffect, ...],
    float,
]:
    data = _mapping(observation, "bot_observation")
    for key in (
        "health",
        "food",
        "position",
        "inventory",
        "armor",
        "deaths",
        "effects",
        "light_samples",
        "fast_trading",
        "pending_book_trade",
    ):
        if key not in data:
            raise ValueError("bot_observation is missing {}".format(key))
    health = float(_number(data["health"], "bot_observation.health"))
    # A dead bot respawns with full health; any death since the reset ends the
    # night as the simulator's player_health <= 0 does.
    deaths = _number(data["deaths"], "bot_observation.deaths", True)
    if deaths < 0:
        raise ValueError("bot_observation.deaths must not be negative")
    if deaths > 0:
        health = 0.0
    food = float(_number(data["food"], "bot_observation.food"))
    position = _position(data["position"], "bot_observation.position")
    armor = float(_number(data["armor"], "bot_observation.armor"))
    effects = data["effects"]
    if not isinstance(effects, list):
        raise ValueError("bot_observation.effects must be a list")
    if not isinstance(data["fast_trading"], bool):
        raise ValueError("bot_observation.fast_trading must be a boolean")
    if not isinstance(data["pending_book_trade"], bool):
        raise ValueError("bot_observation.pending_book_trade must be a boolean")
    player_effects = []
    for index, effect in enumerate(effects):
        entry = _mapping(effect, "bot_observation.effects[{}]".format(index))
        effect_id = entry.get("effect_id")
        amplifier = _number(
            entry.get("amplifier"),
            "bot_observation.effects[{}].amplifier".format(index),
            True,
        )
        duration = _number(
            entry.get("duration_ticks"),
            "bot_observation.effects[{}].duration_ticks".format(index),
            True,
        )
        if not isinstance(effect_id, str) or not effect_id.startswith("minecraft:"):
            raise ValueError("bot_observation effect id must be namespaced")
        if amplifier < 0 or duration < 0:
            raise ValueError("bot_observation effect values must not be negative")
        player_effects.append(PlayerEffect(effect_id, amplifier, duration))

    light_samples = data["light_samples"]
    if not isinstance(light_samples, list) or not light_samples:
        raise ValueError("bot_observation.light_samples must be a non-empty list")
    light_levels = []
    for index, sample in enumerate(light_samples):
        entry = _mapping(sample, "bot_observation.light_samples[{}]".format(index))
        _position(entry.get("position"), "light sample position")
        light = _number(
            entry.get("light"),
            "bot_observation.light_samples[{}].light".format(index),
            True,
        )
        if light < 0 or light > 15:
            raise ValueError("light sample level must be between 0 and 15")
        light_levels.append(light)
    # The share of sample positions a light source reaches (block light above 0),
    # the same quantity as the simulator's lit share of the perimeter.
    lit_fraction = sum(level > 0 for level in light_levels) / float(len(light_levels))
    return (
        health,
        food,
        position,
        inventory_counts(data["inventory"]),
        armor,
        tuple(player_effects),
        lit_fraction,
    )


def _chest_book_count(payload: Any) -> int:
    data = _mapping(payload, "digest_payload")
    chest = _mapping(data.get("chest"), "digest_payload.chest")
    items = chest.get("items")
    if not isinstance(items, list):
        raise ValueError("digest_payload.chest.items must be a list")
    count = 0
    for index, item in enumerate(items):
        entry = _mapping(item, "digest_payload.chest.items[{}]".format(index))
        item_id = entry.get("id")
        item_count = _number(
            entry.get("count"),
            "digest_payload.chest.items[{}].count".format(index),
            True,
        )
        if not isinstance(item_id, str):
            raise ValueError("digest_payload chest item id must be a string")
        if item_id.split(":", 1)[-1] in ("book", "enchanted_book"):
            count += item_count
    return count


def _update_observed_state(
    state: VillageState,
    digest_payload: Any,
    bot_observation: Any,
    world_tick: int,
) -> None:
    digest = _mapping(digest_payload, "digest_payload")
    for key in (
        "villagers",
        "zombie",
        "golem_count",
        "hostile_count",
        "raider_count",
        "raid_active",
        "wall_gaps",
        "chest",
    ):
        if key not in digest:
            raise ValueError("digest_payload is missing {}".format(key))
    health, food, position, counts, armor, effects, lit_fraction = _bot_values(
        bot_observation
    )
    villager_by_uuid = _digest_villagers(digest)
    protected_uuids = areas.protected_villager_uuids()
    state.world_tick = _number(world_tick, "world_tick", True)
    state.location = areas.location_of(position)
    state.route_progress = _route_progress(position, state.location)
    state.player_health = health
    state.player_food = food
    state.armor = armor
    state.player_effects = effects
    state.fast_trading = bot_observation["fast_trading"]
    effect_ids = {effect.effect_id for effect in effects}
    state.bad_omen = "minecraft:bad_omen" in effect_ids
    state.hero_of_the_village = (
        state.hero_of_the_village
        or "minecraft:hero_of_the_village" in effect_ids
    )
    state.villager_health = tuple(
        villager_by_uuid.get(uuid, 0.0) for uuid in protected_uuids
    )
    state.trading_access = any(health > 0.0 for health in state.villager_health)
    zombie = _mapping(digest["zombie"], "digest_payload.zombie")
    if not isinstance(zombie.get("present"), bool):
        raise ValueError("digest_payload.zombie.present must be boolean")
    state.zombie_villagers = 1 if zombie["present"] else 0
    state.cure_ticks_left = _cure_ticks_left(zombie)
    state.golems = _number(digest["golem_count"], "digest_payload.golem_count", True)
    state.hostiles = _number(digest["hostile_count"], "digest_payload.hostile_count", True)
    state.raiders = _number(digest["raider_count"], "digest_payload.raider_count", True)
    if not isinstance(digest["raid_active"], bool):
        raise ValueError("digest_payload.raid_active must be boolean")
    state.raid_active = digest["raid_active"]
    wall_gaps = _mapping(digest["wall_gaps"], "digest_payload.wall_gaps")
    gap_total = len(areas.gap_positions())
    gate_count = sum(
        value == "minecraft:oak_fence_gate" for value in wall_gaps.values()
    )
    state.wall_fraction = gate_count / float(gap_total)
    state.lit_fraction = lit_fraction
    state.books_delivered = _chest_book_count(digest)
    state.golem_progress = 0
    # The bot's first buy_book step opens the trade and the second completes
    # it, as the simulator's trade_progress counts.
    state.trade_progress = 1 if bot_observation["pending_book_trade"] else 0
    for field, value in counts.items():
        setattr(state, field, value)


def _cure_ticks_left(zombie: Mapping[str, Any]) -> int:
    """Ticks until the zombie villager converts; 0 when no cure is under way."""
    if not zombie["present"]:
        return 0
    conversion_time = _number(
        zombie.get("conversion_time"), "digest_payload.zombie.conversion_time", True
    )
    return max(0, conversion_time)


def _route_progress(position: Tuple[int, int, int], location: str) -> float:
    """Share of the route covered; 0 at the hall and the perimeter, as in the simulator."""
    if location not in ("route", "settlement"):
        return 0.0
    waypoints = areas.route_waypoints()
    first_x = waypoints[0][0]
    last_x = waypoints[-1][0]
    return max(0.0, min(1.0, (position[0] - first_x) / float(last_x - first_x)))


def reputation_from_price(
    price: int,
    hero_of_the_village: bool,
    cured_villagers: int,
    mission: VillageMission,
    params: VillageModelParams,
) -> float:
    """Reputation read back from a librarian's book price.

    The game keeps reputation as villager gossip that a bot cannot read, so it
    is recovered by inverting the simulator's pricing rule
    (``VillageEnv.book_price``): price = base x hero factor - cure discount x
    cured - slope x (reputation - 0.5). Prices are whole emeralds, so the
    result moves in steps of 1/slope, and it is clamped to [0, 1] as in the
    simulator. The bot reads the price on ``buy_book``, ``cheap_trade`` and
    the first hall ``wait`` after a cure. At the 1-emerald floor the price is
    only a lower bound, so the caller keeps the higher of the two there.
    """
    if isinstance(price, bool) or not isinstance(price, int) or price < 1:
        raise ValueError("book price must be a positive whole number of emeralds, got {!r}".format(price))
    base = mission.base_book_price * (params.hero_price_factor if hero_of_the_village else 1.0)
    reputation = 0.5 + (base - params.cure_price_discount * cured_villagers - price) / params.reputation_price_slope
    return min(1.0, max(0.0, reputation))


def build_start_state(
    digest_payload: Any, bot_observation: Any, mission: VillageMission
) -> VillageState:
    digest = _mapping(digest_payload, "digest_payload")
    for key in ("tick", "villagers", "zombie", "golem_count", "hostile_count", "raider_count", "wall_gaps"):
        if key not in digest:
            raise ValueError("digest_payload is missing {}".format(key))
    tick = _number(digest["tick"], "digest_payload.tick", True)
    state = MinecraftVillageState(**asdict(dusk_state(mission)))
    _update_observed_state(state, digest, bot_observation, tick)
    return state


class StateTracker:
    def __init__(
        self,
        start_state: VillageState,
        mission: VillageMission,
        zombie_uuid: str | None = None,
        params: VillageModelParams | None = None,
    ) -> None:
        if not isinstance(start_state, VillageState):
            raise ValueError("start_state must be a VillageState")
        if zombie_uuid is not None and not isinstance(zombie_uuid, str):
            raise ValueError("zombie_uuid must be a string or None")
        self._state = start_state.copy()
        self._mission = mission
        self._zombie_uuid = zombie_uuid
        self._params = params or VillageModelParams()
        self._raid_waves = self._params.raid_waves

    @property
    def state(self) -> VillageState:
        return self._state.copy()

    def set_task_status(self, status: str) -> None:
        self._state.task_status = status

    def set_world_tick(self, world_tick: int) -> None:
        self._state.world_tick = _number(world_tick, "world_tick", True)

    def update_from_observation(
        self, bot_observation: Any, world_tick: int, digest_payload: Any = None
    ) -> VillageState:
        if digest_payload is None:
            health, food, position, counts, armor, effects, lit_fraction = _bot_values(
                bot_observation
            )
            self._state.world_tick = _number(world_tick, "world_tick", True)
            self._state.location = areas.location_of(position)
            self._state.route_progress = _route_progress(position, self._state.location)
            self._state.player_health = health
            self._state.player_food = food
            self._state.armor = armor
            self._state.player_effects = effects
            self._state.fast_trading = bot_observation["fast_trading"]
            self._state.trade_progress = 1 if bot_observation["pending_book_trade"] else 0
            self._state.lit_fraction = lit_fraction
            for field, value in counts.items():
                setattr(self._state, field, value)
        else:
            previous_raid_active = self._state.raid_active
            previous_raiders = self._state.raiders
            _update_observed_state(
                self._state, digest_payload, bot_observation, world_tick
            )
            self._track_cure(digest_payload)
            self._track_raid(previous_raid_active, previous_raiders)
            self._invalidate_contract_if_empty()
        return self.state

    def _track_cure(self, digest_payload: Any) -> None:
        digest = _mapping(digest_payload, "digest_payload")
        zombie = _mapping(digest["zombie"], "digest_payload.zombie")
        if zombie["present"]:
            zombie_uuid = zombie.get("uuid")
            if not isinstance(zombie_uuid, str):
                raise ValueError("present zombie must include a string uuid")
            self._zombie_uuid = zombie_uuid
            return
        if self._zombie_uuid is None:
            return
        # A converted villager may come back under a new UUID, so any villager
        # beyond the protected ones counts as the cured zombie villager.
        protected = set(areas.protected_villager_uuids())
        villagers = _digest_villagers(digest)
        if self._zombie_uuid in villagers or any(uuid not in protected for uuid in villagers):
            self._state.cured_villagers += 1
            self._zombie_uuid = None

    def _track_raid(self, previous_raid_active: bool, previous_raiders: int) -> None:
        """Follow the raid's waves as the simulator counts them.

        The boss bar does not show the wave, so waves are counted from the raiders:
        a raid starts with every wave left, and each time the raiders in bounds
        drop to zero while the raid goes on, one wave is cleared. Waves are apart
        by a pause longer than one step, so a cleared wave is always observed.
        """
        state = self._state
        if state.raid_active and not previous_raid_active:
            state.raid_outcome = RAID_NONE
            state.raid_waves_left = self._raid_waves
        elif (
            state.raid_active
            and previous_raiders > 0
            and state.raiders == 0
            and state.raid_waves_left > 1
        ):
            state.raid_waves_left -= 1
        elif previous_raid_active and not state.raid_active:
            if state.villagers_alive == 0:
                state.raid_outcome = RAID_LOST
                if state.task_status == TASK_OPEN:
                    state.contract_valid = False
            elif state.raiders == 0 and state.raid_outcome == RAID_NONE:
                state.raid_outcome = RAID_WON
            state.raid_waves_left = 0

    def _invalidate_contract_if_empty(self) -> None:
        if self._state.task_status == TASK_OPEN and self._state.villagers_alive == 0:
            self._state.contract_valid = False

    def apply_action(self, action: str, accepted: bool, result: Any = None) -> None:
        if not isinstance(action, str) or not isinstance(accepted, bool):
            raise ValueError("action must be a string and accepted must be boolean")
        if not accepted:
            return
        # The bot also reports a price on the first wait in the hall after the
        # cure, since the cured villager's cheaper offers show only when read.
        reports_price = action == "wait" and isinstance(result, dict) and "price" in result
        if action in ("buy_book", "cheap_trade") or reports_price:
            if result is not None:
                result_data = _mapping(result, "result")
                if "price" in result_data:
                    self._state.book_price = _number(
                        result_data["price"], "result.price", True
                    )
                    inferred = reputation_from_price(
                        self._state.book_price,
                        self._state.hero_of_the_village,
                        self._state.cured_villagers,
                        self._mission,
                        self._params,
                    )
                    # A cured villager's price sits at the 1-emerald floor
                    # whatever the reputation, so there it is only a bound.
                    floored = self._state.book_price == 1
                    self._state.reputation = max(self._state.reputation, inferred) if floored else inferred
