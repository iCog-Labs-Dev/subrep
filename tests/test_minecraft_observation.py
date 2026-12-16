from __future__ import annotations

import pytest

from env.minecraft.observation import StateTracker, build_start_state, inventory_counts, reputation_from_price
from village_sim.env import VillageEnv
from village_sim.mission import VillageMission, VillageModelParams
from village_sim.state import dusk_state


MISSION = VillageMission()


def _digest():
    return {
        "tick": 12000,
        "villagers": [
            {"uuid": "1001,0,0,{}".format(index), "health": 20.0, "profession": "minecraft:librarian"}
            for index in range(1, 5)
        ],
        "zombie": {"present": True, "uuid": "1001,0,0,5", "conversion_time": -1},
        "golem_count": 0,
        "hostile_count": 0,
        "raider_count": 0,
        "raid_active": False,
        "wall_gaps": {
            str(index): "minecraft:oak_fence_gate" if index < 6 else "minecraft:air"
            for index in range(10)
        },
        "chest": {"id": "minecraft:chest", "items": []},
    }


def _bot(position=(40, 64, 0)):
    return {
        "health": 20,
        "food": 14,
        "position": list(position),
        "armor": 4,
        "deaths": 0,
        "effects": [],
        "fast_trading": False,
        "pending_book_trade": False,
        # Ten sample positions, three of them lit: the dusk lit share of 0.3.
        "light_samples": [
            {"position": [60 + 2 * index, 64, 1], "light": 7 if index < 3 else 0}
            for index in range(10)
        ],
        "inventory": [
            {"id": "emerald", "count": 20},
            {"id": "torch", "count": 4},
            {"id": "charcoal", "count": 2},
            {"id": "coal", "count": 4},
            {"id": "iron_block", "count": 4},
            {"id": "carved_pumpkin", "count": 1},
            {"id": "cooked_mutton", "count": 3},
            {"id": "splash_potion", "count": 1},
            {"id": "golden_apple", "count": 1},
        ],
    }


def test_build_start_state_maps_real_dusk_values():
    state = build_start_state(_digest(), _bot(), MISSION)
    assert state.world_tick == 12000
    assert state.location == "hall"
    assert state.villager_health == (20.0,) * 4
    assert state.zombie_villagers == 1
    assert state.wall_fraction == 0.6
    assert state.lit_fraction == 0.3
    assert state.emeralds == 20
    assert state.torches == 4
    assert state.cure_kits == 1
    assert state.book_price == MISSION.base_book_price
    assert state.reputation == 0.5
    assert state.armor == 4.0


def test_tracker_updates_live_fields_and_route_progress():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)
    state = tracker.update_from_observation(_bot((68, 64, 1)), 12100)
    assert state.location == "perimeter"
    assert state.route_progress == 0.0
    # The road crosses the perimeter; on it the player is walking the route.
    state = tracker.update_from_observation(_bot((68, 64, 0)), 12100)
    assert state.location == "route"
    assert state.route_progress == pytest.approx(20 / 102)
    changed = _bot((68, 64, 1))
    changed["health"] = 17
    changed["food"] = 9
    changed["inventory"][0]["count"] = 12
    state = tracker.update_from_observation(changed, 12200)
    assert state.player_health == 17
    assert state.player_food == 9
    assert state.emeralds == 12


def test_lit_fraction_is_the_share_of_samples_any_light_reaches():
    bot = _bot()
    bot["light_samples"] = [
        {"position": [60 + 2 * index, 64, 1], "light": level} for index, level in enumerate((1, 15, 0, 0))
    ]
    assert build_start_state(_digest(), bot, MISSION).lit_fraction == 0.5


def test_a_death_since_the_reset_ends_the_night_even_after_respawn():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)
    bot = _bot()
    bot["health"] = 20
    bot["deaths"] = 1

    state = tracker.update_from_observation(bot, 12500)

    assert state.player_health == 0.0
    assert state.night_over(MISSION)


def test_deaths_must_be_a_non_negative_integer():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)
    for bad in (-1, 1.5, True, None):
        bot = _bot()
        bot["deaths"] = bad
        with pytest.raises(ValueError):
            tracker.update_from_observation(bot, 12500)


def test_raid_waves_count_down_as_each_wave_is_cleared():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)

    def observe(tick, raid_active, raiders):
        digest = _digest() | {"tick": tick, "raid_active": raid_active, "raider_count": raiders}
        return tracker.update_from_observation(_bot(), tick, digest)

    assert observe(12100, True, 0).raid_waves_left == 5
    assert observe(12200, True, 5).raid_waves_left == 5
    assert observe(12300, True, 0).raid_waves_left == 4
    assert observe(12400, True, 0).raid_waves_left == 4
    assert observe(12500, True, 6).raid_waves_left == 4
    assert observe(12600, True, 0).raid_waves_left == 3
    ended = observe(12700, False, 0)
    assert ended.raid_waves_left == 0 and ended.raid_outcome == "won"


@pytest.mark.parametrize("reputation, hero, cured", [
    (0.5, False, 0), (0.2, False, 0), (0.8, False, 0), (0.6, True, 0), (0.2, True, 0),
])
def test_reputation_read_from_the_price_inverts_the_simulators_pricing(reputation, hero, cured):
    # Prices round up to whole emeralds, so the price gives a lower bound on
    # reputation within one emerald's worth; at the 1-emerald floor it gives none,
    # which is where a cured villager's price always is.
    state = dusk_state(MISSION)
    state.reputation, state.hero_of_the_village, state.cured_villagers = reputation, hero, cured
    price = VillageEnv().book_price(state)
    assert price > 1
    recovered = reputation_from_price(price, hero, cured, MISSION, VillageModelParams())
    assert reputation - 1.0 / VillageModelParams().reputation_price_slope - 1e-12 <= recovered <= reputation + 1e-12


def test_a_trade_price_updates_reputation_and_a_bad_price_is_refused():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)
    price = MISSION.base_book_price - 1
    tracker.apply_action("cheap_trade", True, {"price": price})
    assert tracker.state.book_price == price
    assert tracker.state.reputation == pytest.approx(0.5 + 1 / 3)
    with pytest.raises(ValueError):
        reputation_from_price(0, False, 0, MISSION, VillageModelParams())


def test_inventory_counts_and_cure_kit():
    inventory = _bot()["inventory"] + [
        {"id": "bow", "count": 1},
        {"id": "arrow", "count": 4},
    ]
    counts = inventory_counts(inventory)
    assert counts["emeralds"] == 20
    assert counts["cure_kits"] == 1
    with pytest.raises(ValueError):
        inventory_counts([{"id": "emerald", "count": -1}])


def test_tracker_does_not_infer_world_changes_from_actions():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)
    with_books = _bot()
    with_books["inventory"].append({"id": "enchanted_book", "count": 3})
    tracker.update_from_observation(with_books, 12000)
    tracker.apply_action("deliver", True)
    tracker.apply_action("place_torch", True)
    tracker.apply_action("build_gate", True)
    tracker.apply_action("set_trade_hotkeys", True)
    for _ in range(4):
        tracker.apply_action("cure_villager", True)
    state = tracker.state
    assert state.books_delivered == 0
    assert state.lit_fraction == pytest.approx(0.3)
    assert state.wall_fraction == pytest.approx(0.6)
    assert state.cured_villagers == 0
    assert state.zombie_villagers == 1
    assert state.fast_trading is False
    assert state.reputation == 0.5
    fast_observation = _bot()
    fast_observation["fast_trading"] = True
    assert tracker.update_from_observation(fast_observation, 12000).fast_trading is True
    before = tracker.state
    tracker.apply_action("build_gate", False)
    assert tracker.state == before


def test_tracker_progress_requires_observed_world_state():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)
    tracker.apply_action("cure_villager", True)
    tracker.apply_action("wait", True)
    tracker.apply_action("cure_villager", True)
    assert tracker.state.cure_ticks_left == 0


def test_a_cure_under_way_and_an_open_book_trade_are_observed():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)
    digest = _digest()
    digest["zombie"]["conversion_time"] = 4321
    bot = _bot()
    bot["pending_book_trade"] = True
    bot["inventory"].append({"id": "arrow", "count": 8})
    state = tracker.update_from_observation(bot, 12100, digest)
    assert (state.cure_ticks_left, state.trade_progress, state.arrows) == (4321, 1, 8)


def test_a_converted_villager_under_a_new_uuid_is_a_cure():
    tracker = StateTracker(
        build_start_state(_digest(), _bot(), MISSION),
        MISSION,
        zombie_uuid="1001,0,0,5",
    )
    digest = _digest()
    digest["zombie"] = {"present": False}
    digest["villagers"].append(
        {"uuid": "7,8,9,10", "health": 20.0, "profession": "minecraft:librarian"}
    )
    state = tracker.update_from_observation(_bot(), 12100, digest)
    assert (state.cured_villagers, state.zombie_villagers) == (1, 0)


def test_tracker_maps_live_world_and_player_effect_observations():
    tracker = StateTracker(
        build_start_state(_digest(), _bot(), MISSION),
        MISSION,
        zombie_uuid="1001,0,0,5",
    )
    digest = _digest()
    digest["zombie"] = {"present": False}
    digest["villagers"].append(
        {"uuid": "1001,0,0,5", "health": 20.0, "profession": "minecraft:farmer"}
    )
    digest["golem_count"] = 1
    digest["hostile_count"] = 2
    digest["raider_count"] = 1
    digest["raid_active"] = True
    digest["wall_gaps"] = {
        str(index): "minecraft:oak_fence_gate" if index < 8 else "minecraft:air"
        for index in range(10)
    }
    digest["chest"]["items"] = [{"id": "minecraft:book", "count": 3}]
    bot = _bot()
    bot["armor"] = 6
    bot["effects"] = [
        {
            "effect_id": "minecraft:weakness",
            "amplifier": 0,
            "duration_ticks": 120,
        },
        {
            "effect_id": "minecraft:bad_omen",
            "amplifier": 0,
            "duration_ticks": 1200,
        },
    ]
    bot["light_samples"] = [
        {"position": sample["position"], "light": 15}
        for sample in bot["light_samples"]
    ]

    state = tracker.update_from_observation(bot, 12345, digest)

    assert state.world_tick == 12345
    assert state.zombie_villagers == 0
    assert state.cured_villagers == 1
    assert state.golems == 1
    assert state.hostiles == 2
    assert state.raiders == 1
    assert state.raid_active is True
    assert state.raid_waves_left == 5
    assert state.bad_omen is True
    assert state.wall_fraction == pytest.approx(0.8)
    assert state.books_delivered == 3
    assert state.armor == 6
    assert state.player_effects[0].effect_id == "minecraft:weakness"
    assert state.player_effects[0].duration_ticks == 120
    assert state.reputation == pytest.approx(0.5)
    assert state.lit_fraction == 1.0


def test_absent_zombie_without_matching_villager_is_not_a_cure():
    tracker = StateTracker(
        build_start_state(_digest(), _bot(), MISSION),
        MISSION,
        zombie_uuid="1001,0,0,5",
    )
    digest = _digest()
    digest["zombie"] = {"present": False}
    state = tracker.update_from_observation(_bot(), 12100, digest)
    assert state.cured_villagers == 0
    assert state.reputation == pytest.approx(0.5)


def test_raid_clear_uses_observed_raid_and_raider_state():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)
    digest = _digest()
    digest["raid_active"] = True
    digest["raider_count"] = 2
    state = tracker.update_from_observation(_bot(), 12100, digest)
    assert state.raid_waves_left == 5
    assert state.raid_outcome == "none"

    digest["raid_active"] = False
    digest["raider_count"] = 0
    state = tracker.update_from_observation(_bot(), 12200, digest)
    assert state.raid_outcome == "won"
    assert state.hero_of_the_village is False
    assert state.raid_waves_left == 0
    assert state.reputation == pytest.approx(0.5)


def test_raid_loss_invalidates_contract_when_protected_villagers_die():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)
    digest = _digest()
    digest["raid_active"] = True
    digest["raider_count"] = 2
    tracker.update_from_observation(_bot(), 12100, digest)

    digest["raid_active"] = False
    digest["raider_count"] = 0
    for villager in digest["villagers"]:
        villager["health"] = 0.0
    state = tracker.update_from_observation(_bot(), 12200, digest)
    assert state.raid_outcome == "lost"
    assert state.hero_of_the_village is False
    assert state.contract_valid is False
    assert state.trading_access is False


def test_fast_trading_uses_one_buy_step():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)
    fast_observation = _bot()
    fast_observation["fast_trading"] = True
    tracker.update_from_observation(fast_observation, 12000)
    tracker.apply_action("buy_book", True)
    assert tracker.state.trade_progress == 0


def test_price_result_is_action_specific():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)
    price = MISSION.base_book_price - 2
    tracker.apply_action("buy_book", True, result={"price": price})
    assert tracker.state.book_price == price
    assert tracker.state.reputation == 1.0  # 0.5 + 2 / 3, clamped
    tracker.apply_action("wait", True, result="done")
    assert tracker.state.reputation == 1.0


def test_the_cured_floor_price_keeps_the_reputation():
    start = build_start_state(_digest(), _bot(), MISSION)
    start.cured_villagers = 1
    tracker = StateTracker(start, MISSION)
    tracker.apply_action("wait", True, result={"price": 1})
    assert tracker.state.book_price == 1
    assert tracker.state.reputation == 0.5


def test_a_wait_that_reports_the_cured_price_updates_it():
    tracker = StateTracker(build_start_state(_digest(), _bot(), MISSION), MISSION)
    tracker.apply_action("wait", True, result={"status": "ok"})
    assert tracker.state.book_price == MISSION.base_book_price
    tracker.apply_action("wait", True, result={"price": 1})
    assert tracker.state.book_price == 1


def test_malformed_bot_observation_raises():
    state = build_start_state(_digest(), _bot(), MISSION)
    tracker = StateTracker(state, MISSION)
    with pytest.raises(ValueError):
        tracker.update_from_observation({"health": 20, "food": 14, "inventory": []}, 12000)
    with pytest.raises(ValueError):
        tracker.update_from_observation(
            {"health": 20, "food": 14, "position": [40, 64, 0], "inventory": {}},
            12000,
        )
