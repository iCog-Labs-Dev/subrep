"""Tests for the Village Defense & Trade simulator, its options and paired rollouts."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from certification.cds_test import CDSGate
from env.base_env import SubRepBaseEnv, validate_env_metadata
from village_sim.env import ACTIONS, VillageEnv
from village_sim.mission import VillageMission, VillageModelParams
from village_sim.motives import MOTIVE_NAMES, PSI_NAMES, phi, psi, shelter
from village_sim.options import (
    ARCHER_KITE,
    CANDIDATE_OPTIONS,
    DISCOUNT_CHAIN,
    GATE_THEN_ARCHER,
    GOLEM_THEN_TORCHES,
    IRON_GOLEM_SPAWN,
    OPTIONS,
    PROTECTED_WAIT,
    REPUTATION_FIRST,
    RETURN_TO_VILLAGE,
    SAFE_SPRINT_PATH_FOLLOW,
    SWING_GATE_BARRICADE,
    TORCH_CORRIDOR,
    TRADE_MENU_HOTKEYS,
    composite,
)
from village_sim.rollouts import evaluate_option, paired_rollout, return_scale, run_option, steps_to_sunrise
from village_sim.state import (
    RAID_LOST,
    RAID_WON,
    TASK_DELIVERED,
    TASK_FAILED,
    VillageState,
    dusk_state,
    sample_start_state,
)

MISSION = VillageMission()
PARAMS = VillageModelParams()
GAMMA = 0.99
SAFETY, REPUTATION, DEADLINE, INVENTORY, SUSTAINABILITY, INFRASTRUCTURE = range(6)


def _env_at(state: VillageState, seed: int = 0) -> VillageEnv:
    env = VillageEnv()
    env.reset(seed=seed, options={"state": state})
    return env


def _dusk(**changes) -> VillageState:
    state = dusk_state()
    for key, value in changes.items():
        setattr(state, key, value)
    return state


def _night_state(**changes) -> VillageState:
    return _dusk(world_tick=15000, **changes)


def _mean_delta(option, start, seeds=range(20)) -> tuple[float, np.ndarray]:
    outcomes = evaluate_option(VillageEnv(), option, start, seeds, GAMMA)
    return float(np.mean([o.delta_r for o in outcomes])), np.mean([o.delta_n for o in outcomes], axis=0)


# ── Mission and state ───────────────────────────────────────────────────────

def test_mission_night_and_contract_sizes():
    assert MISSION.night_steps == 110
    assert MISSION.books_required == 3


def test_dusk_state_matches_mission():
    state = dusk_state()
    assert state.world_tick == MISSION.dusk_tick
    assert len(state.villager_health) == MISSION.protected_villagers
    assert state.book_price == MISSION.base_book_price
    assert state.location == "hall"


def test_unknown_location_is_rejected():
    with pytest.raises(ValueError, match="location"):
        VillageState(location="nether")


def test_sampled_start_states_are_reproducible_and_varied():
    first = sample_start_state(random.Random(5))
    again = sample_start_state(random.Random(5))
    assert first == again
    states = [sample_start_state(random.Random(seed)) for seed in range(20)]
    assert len({(s.emeralds, s.coal, s.lit_fraction) for s in states}) > 10
    for s in states:
        assert MISSION.dusk_tick <= s.world_tick < MISSION.sunrise_tick
        assert 0.0 <= s.lit_fraction <= 1.0 and 0.0 <= s.wall_fraction <= 1.0


def test_librarians_gate_trading():
    state = dusk_state()
    assert state.can_trade(MISSION)
    state.villager_health = (0.0, 0.0, 20.0, 20.0)
    assert not state.can_trade(MISSION)
    state.villager_health = (0.0, 5.0, 20.0, 20.0)
    state.trading_access = False
    assert not state.can_trade(MISSION)


# ── Motive features and model context ───────────────────────────────────────

def test_motive_names_are_canonical():
    assert MOTIVE_NAMES == [
        "Safety", "Reputation", "DeadlineSlack", "InventoryValue", "Sustainability", "Infrastructure",
    ]


@pytest.mark.parametrize("seed", range(10))
def test_phi_is_bounded_float32_six_vector(seed):
    for state in (dusk_state(), sample_start_state(random.Random(seed))):
        vector = phi(state)
        assert vector.shape == (6,) and vector.dtype == np.float32
        assert np.all(vector >= 0.0) and np.all(vector <= 1.0)


def test_phi_stays_bounded_in_extreme_states():
    state = dusk_state()
    state.world_tick = MISSION.sunrise_tick + 500
    state.villager_health = (0.0,) * 4
    state.player_health = 0.0
    state.hostiles = 500
    state.raid_active, state.raiders, state.raid_waves_left = True, 50, 3
    state.emeralds, state.coal, state.iron_blocks = 10_000, 100, 100
    vector = phi(state)
    assert np.all(np.isfinite(vector)) and np.all(vector >= 0.0) and np.all(vector <= 1.0)


def test_safety_falls_with_casualties_hostiles_and_raids():
    base = phi(dusk_state())[SAFETY]
    assert phi(_night_state(villager_health=(0.0, 20.0, 20.0, 20.0)))[SAFETY] < base
    assert phi(_night_state(hostiles=4))[SAFETY] < base
    assert phi(_night_state(raid_active=True, raiders=3, raid_waves_left=3))[SAFETY] < base


def test_a_casualty_scales_safety_down_by_the_share_of_villagers_lost():
    healthy = phi(_night_state())[SAFETY]
    one_dead = phi(_night_state(villager_health=(0.0, 20.0, 20.0, 20.0)))[SAFETY]
    assert one_dead == pytest.approx(0.75 * healthy, rel=1e-5)
    assert phi(_night_state(villager_health=(0.0,) * 4))[SAFETY] == 0.0


def test_a_dead_player_has_no_safety_and_a_wounded_one_keeps_it():
    # Safety is about villager and player death (the paper, section 2.1), so a
    # player death after delivery is not worth only its share of health.
    assert phi(_night_state(player_health=0.0))[SAFETY] == 0.0
    wounded = phi(_night_state(player_health=6.0))[SAFETY]
    assert 0.0 < wounded < phi(_night_state())[SAFETY]


def test_shelter_rises_with_light_walls_and_golems():
    base = shelter(dusk_state(), PARAMS)
    lit = dusk_state()
    lit.lit_fraction = 0.9
    walled = dusk_state()
    walled.wall_fraction = 0.9
    guarded = dusk_state()
    guarded.golems = 1
    assert shelter(lit, PARAMS) > base
    assert shelter(walled, PARAMS) > base
    assert shelter(guarded, PARAMS) > base


def test_reputation_is_zero_once_the_contract_is_invalid():
    state = dusk_state()
    state.contract_valid = False
    assert phi(state)[REPUTATION] == 0.0


def test_deadline_slack_tracks_time_and_remaining_work():
    early, late = dusk_state(), dusk_state()
    late.world_tick += 3000
    assert phi(late)[DEADLINE] < phi(early)[DEADLINE]

    with_books = dusk_state()
    with_books.books = 3
    assert phi(with_books)[DEADLINE] > phi(early)[DEADLINE]

    hotkeys = dusk_state()
    hotkeys.fast_trading = True
    assert phi(hotkeys)[DEADLINE] > phi(early)[DEADLINE]


def test_a_settled_contract_has_a_constant_deadline_slack():
    for status, slack in ((TASK_DELIVERED, 1.0), (TASK_FAILED, 0.0)):
        early, late = _dusk(task_status=status), _dusk(task_status=status, world_tick=20000)
        assert phi(early)[DEADLINE] == phi(late)[DEADLINE] == slack


def test_dying_on_the_way_home_earns_no_deadline_slack():
    home = _dusk(world_tick=14100, location="settlement", route_progress=1.0,
                 books_delivered=3, task_status=TASK_DELIVERED)
    for seed in range(10):
        outcome = paired_rollout(VillageEnv(), RETURN_TO_VILLAGE, home, seed=seed, gamma=GAMMA)
        assert outcome.delta_n[DEADLINE] == pytest.approx(0.0, abs=1e-6)


def test_inventory_value_counts_delivered_carried_and_affordable_books():
    state = dusk_state()
    assert phi(state)[INVENTORY] == pytest.approx(1.0)
    state.book_price = 7
    assert phi(state)[INVENTORY] == pytest.approx(2 * 8 / 24)
    state.book_price = 6
    state.villager_health = (0.0, 0.0, 20.0, 20.0)
    assert phi(state)[INVENTORY] == 0.0
    state.books = 1
    assert phi(state)[INVENTORY] == pytest.approx(8 / 24)


def test_sustainability_ignores_renewable_charcoal():
    state = dusk_state()
    charcoal_used = dusk_state()
    charcoal_used.charcoal = 0
    coal_used = dusk_state()
    coal_used.coal -= 2
    assert phi(charcoal_used)[SUSTAINABILITY] == phi(state)[SUSTAINABILITY]
    assert phi(coal_used)[SUSTAINABILITY] < phi(state)[SUSTAINABILITY]


def test_sustainability_is_the_mean_of_coal_and_food_and_ignores_iron():
    state = dusk_state()
    no_iron = dusk_state()
    no_iron.iron_blocks = 0
    coal = state.coal / MISSION.coal_capacity
    food_capacity = 20.0 + MISSION.food_item_capacity * MISSION.food_item_value
    food = (state.player_food + state.food_items * MISSION.food_item_value) / food_capacity
    assert phi(state)[SUSTAINABILITY] == pytest.approx((coal + food) / 2.0)
    assert phi(no_iron)[SUSTAINABILITY] == phi(state)[SUSTAINABILITY]


def test_blocked_trading_access_halves_infrastructure():
    open_state, blocked = dusk_state(), dusk_state()
    blocked.trading_access = False
    assert phi(blocked)[INFRASTRUCTURE] == pytest.approx(0.5 * phi(open_state)[INFRASTRUCTURE])


@pytest.mark.parametrize("seed", range(5))
def test_psi_matches_its_names_and_is_bounded(seed):
    vector = psi(sample_start_state(random.Random(seed)))
    assert vector.shape == (len(PSI_NAMES),)
    assert len(set(PSI_NAMES)) == len(PSI_NAMES)
    assert np.all(np.isfinite(vector)) and np.all(vector >= 0.0) and np.all(vector <= 1.0)
    assert np.allclose(vector[:6], phi(sample_start_state(random.Random(seed))))


# ── Environment contract and dynamics ───────────────────────────────────────

def test_env_satisfies_the_shared_contract():
    env = VillageEnv(seed=1)
    assert isinstance(env, SubRepBaseEnv)
    validate_env_metadata(env.metadata)
    assert env.metadata["motive_names"] == MOTIVE_NAMES
    state, info = env.reset()
    assert state == dusk_state() and info == {}
    _, motives, terminated, truncated, info = env.step("wait")
    assert motives.shape == (6,) and not terminated and not truncated
    assert info["task_payoff"] == 0.0


def test_step_returns_phi_of_the_state_the_action_leads_to():
    env = _env_at(dusk_state())
    state, motives, *_ = env.step("move_perimeter")
    assert np.array_equal(motives, phi(state))


def test_reset_restores_a_saved_state_as_a_copy():
    saved = _night_state(hostiles=2, emeralds=11)
    env = VillageEnv()
    state, _ = env.reset(seed=3, options={"state": saved})
    assert state == saved
    state.emeralds = 0
    saved.emeralds = 0
    assert env.state.emeralds == 11


def test_reset_rejects_a_non_state_option():
    with pytest.raises(ValueError, match="VillageState"):
        VillageEnv().reset(options={"state": {"emeralds": 3}})


def test_same_seed_and_actions_give_the_same_trace():
    def trace(seed):
        env = _env_at(_night_state(location="perimeter"), seed)
        return [env.step(action)[0] for action in ["wait", "place_torch", "wait", "move_hall", "wait"]]

    assert trace(4) == trace(4)
    assert any(trace(seed) != trace(4) for seed in range(5, 15))


def test_unknown_action_is_rejected_without_changing_state():
    env = _env_at(dusk_state())
    before = env.state.copy()
    with pytest.raises(ValueError, match="Unknown village action"):
        env.step("fly")
    assert env.state == before


@pytest.mark.parametrize("state_changes, action", [
    ({}, "move_hall"),
    ({"location": "perimeter"}, "move_perimeter"),
    ({}, "place_torch"),
    ({"charcoal": 0, "coal": 0}, "craft_torches"),
    ({"iron_blocks": 0}, "build_golem"),
    ({"emeralds": 3}, "buy_book"),
    ({"location": "perimeter"}, "buy_book"),
    ({"cure_kits": 0}, "cure_villager"),
    ({}, "shoot"),
    ({}, "deliver"),
    ({}, "return_route"),
    ({"player_food": 4.0}, "sprint_route"),
    ({"fast_trading": True}, "set_trade_hotkeys"),
])
def test_unmet_preconditions_are_rejected_without_changing_state(state_changes, action):
    state = dusk_state()
    for key, value in state_changes.items():
        setattr(state, key, value)
    env = _env_at(state)
    before = env.state.copy()
    with pytest.raises(ValueError, match="Cannot"):
        env.step(action)
    assert env.state == before


def test_every_action_has_a_named_precondition_or_none():
    assert len(set(ACTIONS)) == len(ACTIONS) == 17


def test_torches_are_crafted_from_charcoal_first_then_coal():
    env = _env_at(dusk_state())
    env.step("craft_torches")
    assert (env.state.charcoal, env.state.coal, env.state.torches) == (1, 4, 8)
    env.state.charcoal = 0
    env.step("craft_torches")
    assert (env.state.coal, env.state.torches) == (3, 12)


def test_placing_torches_and_gates_raises_defences():
    env = _env_at(_dusk(location="perimeter"))
    env.step("place_torch")
    env.step("build_gate")
    assert env.state.lit_fraction == pytest.approx(0.3 + PARAMS.torch_light_gain)
    assert env.state.wall_fraction == pytest.approx(0.6 + PARAMS.gate_wall_gain)
    assert env.state.torches == 3


def test_golem_is_built_in_one_step_from_iron_and_a_pumpkin():
    env = _env_at(dusk_state())
    env.step("build_golem")
    assert (env.state.golems, env.state.iron_blocks, env.state.pumpkins) == (1, 0, 0)


def test_interrupting_a_multi_step_action_loses_its_progress():
    env = _env_at(dusk_state())
    env.step("buy_book")
    env.step("wait")
    env.step("buy_book")
    assert env.state.books == 0


def test_buying_a_book_takes_two_steps_or_one_with_hotkeys():
    env = _env_at(dusk_state())
    env.step("buy_book")
    assert env.state.books == 0
    env.step("buy_book")
    assert (env.state.books, env.state.emeralds) == (1, 20 - MISSION.base_book_price)

    fast = dusk_state()
    fast.fast_trading = True
    env = _env_at(fast)
    env.step("buy_book")
    assert env.state.books == 1


def test_cheap_trades_raise_reputation_and_ten_take_one_emerald_off():
    env = _env_at(dusk_state())
    env.step("cheap_trade")
    env.step("cheap_trade")
    assert env.state.reputation == pytest.approx(0.5 + 2 / 30)
    assert env.state.book_price == MISSION.base_book_price
    for _ in range(8):
        env.step("cheap_trade")
    assert env.state.reputation == pytest.approx(0.5 + 10 / 30)
    assert env.state.book_price == MISSION.base_book_price - 1 and env.state.emeralds == 10


def test_a_cure_converts_the_zombie_villager_later_and_discounts_books():
    env = _env_at(dusk_state())
    env.step("cure_villager")
    s = env.state
    assert (s.cured_villagers, s.zombie_villagers, s.cure_kits) == (0, 1, 0)
    assert PARAMS.cure_min_ticks - MISSION.ticks_per_step <= s.cure_ticks_left <= PARAMS.cure_max_ticks
    with pytest.raises(ValueError, match="Cannot cure_villager"):
        env.step("cure_villager")
    steps = 1
    while env.state.zombie_villagers:
        env.step("wait")
        steps += 1
    s = env.state
    assert PARAMS.cure_min_ticks <= steps * MISSION.ticks_per_step <= PARAMS.cure_max_ticks + MISSION.ticks_per_step
    assert (s.cured_villagers, s.cure_ticks_left) == (1, 0)
    assert s.book_price == max(1, MISSION.base_book_price - PARAMS.cure_price_discount)


def test_hunger_and_starvation():
    env = _env_at(_dusk(player_food=0.0))
    env.step("wait")
    assert env.state.player_health == 20.0 - PARAMS.starvation_damage
    env.step("eat")
    assert env.state.player_food == MISSION.food_item_value - PARAMS.hunger_per_step
    assert env.state.player_health == 20.0 - PARAMS.starvation_damage
    env = _env_at(dusk_state())
    env.step("sprint_route")
    assert env.state.player_food == dusk_state().player_food - PARAMS.sprint_hunger_per_step


def test_hostiles_spawn_only_at_night_and_golems_kill_them():
    env = _env_at(dusk_state(), seed=1)
    for _ in range(5):
        env.step("wait")
    assert env.state.hostiles == 0

    dark = _night_state(lit_fraction=0.0, wall_fraction=0.0)
    totals = []
    for seed in range(10):
        env = _env_at(dark, seed)
        for _ in range(10):
            env.step("wait")
        totals.append(env.state.hostiles)
    assert np.mean(totals) > 5

    guarded = _night_state(lit_fraction=0.0, wall_fraction=0.0, golems=2)
    guarded_totals = []
    for seed in range(10):
        env = _env_at(guarded, seed)
        for _ in range(10):
            env.step("wait")
        guarded_totals.append(env.state.hostiles)
    assert np.mean(guarded_totals) < np.mean(totals)


def _raid_state(**changes) -> VillageState:
    raid = {"raid_active": True, "raid_waves_left": PARAMS.raid_waves, "raiders": 0}
    return _night_state(**{**raid, **changes})


def test_clearing_every_raid_wave_wins_hero_of_the_village():
    defended = _raid_state(wall_fraction=1.0, location="perimeter", golems=4, arrows=MISSION.night_steps)
    env = _env_at(defended, seed=2)
    for _ in range(MISSION.night_steps):
        if not env.state.raid_active:
            break
        env.step("shoot" if env.state.threats else "wait")
    s = env.state
    assert s.raid_outcome == RAID_WON and s.hero_of_the_village
    assert s.book_price < MISSION.base_book_price


def test_losing_a_raid_invalidates_the_contract():
    env = _env_at(_raid_state(raiders=6, villager_health=(1.0, 1.0, 1.0, 1.0), wall_fraction=0.0), seed=0)
    for _ in range(20):
        _, _, terminated, _, info = env.step("wait")
        if terminated:
            break
    assert env.state.raid_outcome == RAID_LOST
    assert env.state.task_status == TASK_FAILED and info["task_payoff"] == -1.0


def test_delivering_pays_once_and_the_night_goes_on_until_sunrise():
    env = _env_at(_dusk(location="settlement", books=3, world_tick=MISSION.sunrise_tick - 300))
    _, _, terminated, _, info = env.step("deliver")
    assert not terminated and info["task_payoff"] == 1.0
    assert env.state.task_status == TASK_DELIVERED
    _, _, terminated, _, info = env.step("wait")
    assert not terminated and info["task_payoff"] == 0.0
    _, _, terminated, _, info = env.step("wait")
    assert terminated and info["task_payoff"] == 0.0
    assert env.state.task_status == TASK_DELIVERED
    with pytest.raises(ValueError, match="over"):
        env.step("wait")


def test_a_raid_lost_after_delivery_leaves_the_contract_delivered():
    state = _raid_state(raiders=6, villager_health=(1.0, 1.0, 1.0, 1.0), wall_fraction=0.0)
    state.task_status, state.books_delivered, state.location = TASK_DELIVERED, 3, "settlement"
    env = _env_at(state, seed=0)
    for _ in range(20):
        _, _, terminated, _, info = env.step("wait")
        assert info["task_payoff"] == 0.0
        if env.state.raid_outcome == RAID_LOST:
            break
    assert env.state.raid_outcome == RAID_LOST
    assert env.state.contract_valid and env.state.task_status == TASK_DELIVERED


def test_sheltered_villagers_are_safe_from_hostile_mobs_but_not_from_raiders():
    swarm = _night_state(hostiles=30, lit_fraction=0.0, wall_fraction=0.0)
    env = _env_at(swarm, seed=1)
    for _ in range(10):
        env.step("wait")
    assert env.state.villager_health == swarm.villager_health

    exposed = VillageEnv(params=VillageModelParams(villagers_shelter_from_hostiles=False))
    exposed.reset(seed=1, options={"state": swarm})
    for _ in range(10):
        exposed.step("wait")
    assert sum(exposed.state.villager_health) < sum(swarm.villager_health)

    raided = _env_at(_raid_state(raiders=6, wall_fraction=0.0), seed=1)
    for _ in range(10):
        if raided.step("wait")[2]:
            break
    assert sum(raided.state.villager_health) < sum(swarm.villager_health)


def test_sunrise_without_delivery_fails_the_contract():
    env = _env_at(_dusk(world_tick=MISSION.sunrise_tick - 100))
    _, _, terminated, _, info = env.step("wait")
    assert terminated and info["task_payoff"] == -1.0
    assert env.state.hostiles == 0


def test_player_death_fails_the_contract():
    env = _env_at(_night_state(location="perimeter", player_health=1.0, hostiles=30, armor=0.0), seed=1)
    _, _, terminated, _, info = env.step("wait")
    assert terminated and info["task_payoff"] == -1.0


# ── Options ─────────────────────────────────────────────────────────────────

def test_option_ids_are_unique_and_the_baseline_is_named():
    assert len(OPTIONS) == len(CANDIDATE_OPTIONS) + 1
    assert PROTECTED_WAIT.group == "baseline"
    assert all(option.max_steps > 0 for option in CANDIDATE_OPTIONS)


def test_the_protected_wait_retreats_and_eats_but_never_spends():
    env = _env_at(_dusk(location="perimeter", player_food=5.0))
    rollout = run_option(env, PROTECTED_WAIT, env.state.copy(), seed=0, gamma=GAMMA, horizon=3)
    assert rollout.env_steps == 3
    s = env.state
    assert s.location == "hall" and s.food_items == 2
    assert (s.emeralds, s.coal, s.charcoal, s.torches) == (20, 4, 2, 4)


def test_trade_hotkeys_are_offered_only_while_books_are_still_needed():
    assert TRADE_MENU_HOTKEYS.can_start(dusk_state(), MISSION)
    assert not TRADE_MENU_HOTKEYS.can_start(_dusk(books=3), MISSION)
    assert not TRADE_MENU_HOTKEYS.can_start(_dusk(fast_trading=True), MISSION)


def test_an_option_cannot_start_outside_its_initiation_set():
    with pytest.raises(ValueError, match="cannot start"):
        ARCHER_KITE.new_run(dusk_state(), MISSION)


@pytest.mark.parametrize("seed", range(40))
def test_every_startable_option_runs_to_completion_from_sampled_states(seed):
    rng = random.Random(seed)
    start = sample_start_state(rng)
    if rng.random() < 0.5:
        start.world_tick = 15000
        start.hostiles = rng.randint(0, 4)
    if rng.random() < 0.3:
        start.raid_active, start.raid_waves_left, start.raiders = True, 3, 3
    if rng.random() < 0.3:
        start.books = 3
    env = VillageEnv()
    for option in CANDIDATE_OPTIONS:
        if option.can_start(start, MISSION):
            rollout = run_option(env, option, start, seed, GAMMA)
            assert 1 <= rollout.option_steps <= option.max_steps
            assert rollout.env_steps <= steps_to_sunrise(start, MISSION)


def test_torch_corridor_places_four_torches_at_the_perimeter():
    env = VillageEnv()
    run_option(env, TORCH_CORRIDOR, _dusk(torches=0), seed=0, gamma=GAMMA)
    assert env.state.lit_fraction == pytest.approx(0.3 + 4 * PARAMS.torch_light_gain)
    assert env.state.charcoal == 1 and env.state.coal == 4


def test_discount_chain_ends_once_the_cure_is_under_way():
    env = VillageEnv()
    rollout = run_option(env, DISCOUNT_CHAIN, dusk_state(), seed=0, gamma=GAMMA)
    assert rollout.stop_reason == "done" and rollout.option_steps == 1
    curing = _dusk(cure_kits=0, cure_ticks_left=4000)
    assert not DISCOUNT_CHAIN.can_start(curing, MISSION)


def test_discount_chain_buys_cheap_books_once_the_villager_is_cured():
    cured = _dusk(zombie_villagers=0, cured_villagers=1, book_price=1)
    run = DISCOUNT_CHAIN.run_type(_dusk(), MISSION)
    assert run.act(cured) == "buy_book"
    assert not run.done(cured)


def test_safe_sprint_delivers_a_carried_contract():
    env = VillageEnv()
    rollout = run_option(env, SAFE_SPRINT_PATH_FOLLOW, _dusk(books=3), seed=0, gamma=GAMMA)
    assert rollout.task_status == TASK_DELIVERED
    assert rollout.payoff > 0.9


def _road_damage(world_tick: int, seeds=range(200)) -> float:
    loss = 0.0
    for seed in seeds:
        env = _env_at(_dusk(world_tick=world_tick, location="route", route_progress=0.2), seed=seed)
        loss += 20.0 - env.step("walk_route")[0].player_health
    return loss / len(seeds)


def test_the_night_road_grows_dangerous_as_mobs_spawn_outside():
    assert _road_damage(PARAMS.hostile_spawn_start_tick - 2 * MISSION.ticks_per_step) == 0.0
    early = _road_damage(PARAMS.hostile_spawn_start_tick)
    late = _road_damage(PARAMS.hostile_spawn_start_tick + PARAMS.route_danger_ramp_ticks)
    plateau = PARAMS.route_hit_chance * PARAMS.route_damage * (1.0 - dusk_state().armor / 25.0)
    assert 0.0 <= early < late / 5
    assert late == pytest.approx(plateau, rel=0.3)


def test_a_knock_back_from_the_road_sends_the_delivery_back_through_the_hall():
    params = VillageModelParams(route_pushback_chance=1.0, route_hit_chance=0.0)
    env = VillageEnv(params=params)
    late = _dusk(books=3, world_tick=PARAMS.hostile_spawn_start_tick + params.route_danger_ramp_ticks)
    env.reset(seed=0, options={"state": late})
    state = env.step("sprint_route")[0]
    assert (state.location, state.route_progress) == ("perimeter", 0.0)
    run = SAFE_SPRINT_PATH_FOLLOW.new_run(late, MISSION)
    assert run.act(state) == "move_hall"
    home = RETURN_TO_VILLAGE.new_run(_dusk(location="route", route_progress=0.5), MISSION)
    assert home.act(state) == "move_hall"


def test_return_route_walks_back_from_the_settlement_to_the_hall():
    env = _env_at(_dusk(location="settlement", route_progress=1.0))
    for _ in range(MISSION.route_steps - 1):
        state = env.step("return_route")[0]
        assert state.location == "route" and 0.0 < state.route_progress < 1.0
    state = env.step("return_route")[0]
    assert state.location == "hall" and state.route_progress == 0.0


def test_return_to_village_brings_the_player_home_after_delivery():
    start = _dusk(location="settlement", route_progress=1.0, books_delivered=3, task_status=TASK_DELIVERED)
    env = VillageEnv()
    rollout = run_option(env, RETURN_TO_VILLAGE, start, seed=0, gamma=GAMMA)
    assert env.state.location == "hall"
    assert rollout.stop_reason == "done"
    assert rollout.option_steps == MISSION.route_steps


def test_return_to_village_never_abandons_carried_books_or_starts_at_home():
    assert RETURN_TO_VILLAGE.can_start(_dusk(location="settlement", route_progress=1.0), MISSION)
    assert not RETURN_TO_VILLAGE.can_start(_dusk(location="settlement", route_progress=1.0, books=3), MISSION)
    assert not RETURN_TO_VILLAGE.can_start(dusk_state(), MISSION)


def _option_actions(option, start, seed=0) -> list[str]:
    env, run, state, actions = _env_at(start, seed), option.new_run(start, MISSION), start, []
    while len(actions) < option.max_steps and not (actions and run.done(state)):
        actions.append(run.act(state))
        state = env.step(actions[-1])[0]
    return actions


def test_a_composite_runs_its_second_option_after_the_first():
    actions = _option_actions(GATE_THEN_ARCHER, _night_state(hostiles=3))
    assert actions[:3] == ["move_perimeter", "build_gate", "build_gate"]
    assert actions[3:] and set(actions[3:]) == {"shoot"}


def test_a_composite_stops_after_the_first_option_when_the_second_cannot_start():
    start = dusk_state()
    assert start.threats == 0
    alone = run_option(VillageEnv(), SWING_GATE_BARRICADE, start, seed=0, gamma=GAMMA)
    chained = run_option(VillageEnv(), GATE_THEN_ARCHER, start, seed=0, gamma=GAMMA)
    assert chained == alone


def test_golem_then_torches_builds_a_golem_and_lights_the_perimeter():
    start = dusk_state()
    env = VillageEnv()
    rollout = run_option(env, GOLEM_THEN_TORCHES, start, seed=0, gamma=GAMMA)
    assert rollout.stop_reason == "done"
    assert env.state.golems == start.golems + 1
    assert env.state.lit_fraction > start.lit_fraction
    assert GOLEM_THEN_TORCHES.max_steps == IRON_GOLEM_SPAWN.max_steps + TORCH_CORRIDOR.max_steps


def test_a_composite_starts_only_where_its_first_option_can():
    assert not GOLEM_THEN_TORCHES.can_start(_dusk(iron_blocks=0), MISSION)
    assert GATE_THEN_ARCHER.can_start(dusk_state(), MISSION)


def test_a_composite_of_one_option_twice_is_refused():
    with pytest.raises(ValueError, match="two different options"):
        composite("gate_twice_v1", "defend", SWING_GATE_BARRICADE, SWING_GATE_BARRICADE)


def test_archer_kite_shoots_from_the_perimeter_until_out_of_arrows():
    env = VillageEnv()
    rollout = run_option(env, ARCHER_KITE, _night_state(hostiles=8, arrows=2), seed=0, gamma=GAMMA)
    assert rollout.stop_reason == "done"
    assert rollout.option_steps == 3
    assert env.state.arrows == 0
    assert not ARCHER_KITE.can_start(env.state, MISSION)


def test_archer_kite_ends_when_the_threats_are_gone():
    run = ARCHER_KITE.run_type(_night_state(hostiles=1), MISSION)
    assert run.done(_night_state(hostiles=0, location="perimeter"))


def test_shooting_needs_the_perimeter_and_an_arrow():
    with pytest.raises(ValueError, match="Cannot shoot"):
        _env_at(_night_state(hostiles=2)).step("shoot")
    with pytest.raises(ValueError, match="Cannot shoot"):
        _env_at(_night_state(hostiles=2, location="perimeter", arrows=0)).step("shoot")
    env = _env_at(_night_state(hostiles=2, location="perimeter"))
    env.step("shoot")
    assert env.state.arrows == 7


# ── Paired rollouts ─────────────────────────────────────────────────────────

def test_return_scale_is_the_inverse_discounted_horizon():
    assert return_scale(1.0, 4) == 0.25
    assert return_scale(GAMMA, 12) == pytest.approx(1.0 / sum(GAMMA ** t for t in range(12)))
    with pytest.raises(ValueError):
        return_scale(GAMMA, 0)


def test_paired_rollouts_are_reproducible_and_bounded():
    start = _night_state(hostiles=2)
    first = paired_rollout(VillageEnv(), SWING_GATE_BARRICADE, start, seed=9, gamma=GAMMA)
    again = paired_rollout(VillageEnv(), SWING_GATE_BARRICADE, start, seed=9, gamma=GAMMA)
    assert first == again
    for side in (first.candidate, first.baseline):
        assert all(0.0 <= v <= 1.0 for v in side.motives)
    assert first.delta_r == first.candidate.payoff - first.baseline.payoff
    assert np.allclose(first.delta_n, np.subtract(first.candidate.motives, first.baseline.motives))


def test_motive_returns_absorb_rounding_but_reject_real_overflow():
    from village_sim.rollouts import _motive_return

    assert _motive_return(np.array([1.0 + 1e-7, -1e-7])) == (1.0, 0.0)
    with pytest.raises(ValueError, match="outside"):
        _motive_return(np.array([1.01]))


def test_the_baseline_against_itself_has_zero_deltas():
    outcome = paired_rollout(VillageEnv(), PROTECTED_WAIT, _night_state(hostiles=3), seed=4, gamma=GAMMA)
    assert outcome.delta_r == 0.0
    assert np.all(outcome.delta_n == 0.0)


def test_a_rollout_that_ends_early_keeps_its_final_state_for_the_horizon():
    env = VillageEnv()
    starving = _dusk(player_health=1.0, player_food=0.0, food_items=0)
    rollout = run_option(env, PROTECTED_WAIT, starving, 0, GAMMA)
    assert rollout.env_steps == 1 and rollout.task_status == TASK_FAILED
    assert np.allclose(rollout.motives, phi(env.state), atol=1e-6)


def test_the_evaluation_horizon_runs_to_sunrise():
    assert steps_to_sunrise(dusk_state(), MISSION) == MISSION.night_steps
    assert steps_to_sunrise(_dusk(world_tick=MISSION.sunrise_tick - 10), MISSION) == 1
    assert steps_to_sunrise(_dusk(world_tick=MISSION.sunrise_tick + 500), MISSION) == 1
    outcome = paired_rollout(VillageEnv(), TRADE_MENU_HOTKEYS, dusk_state(), seed=0, gamma=GAMMA)
    assert outcome.horizon == MISSION.night_steps


def test_the_payoff_is_not_a_function_of_the_motives():
    outcome = paired_rollout(VillageEnv(), SAFE_SPRINT_PATH_FOLLOW, _dusk(books=3), seed=0, gamma=GAMMA)
    assert outcome.delta_r > 0.9
    assert abs(outcome.delta_r - float(np.sum(outcome.delta_n))) > 0.5


def test_paired_outcome_serialises_to_json():
    outcome = paired_rollout(VillageEnv(), TRADE_MENU_HOTKEYS, dusk_state(), seed=0, gamma=GAMMA)
    record = json.loads(json.dumps(outcome.to_dict()))
    assert record["option_id"] == "trade_menu_hotkeys_v1"
    assert record["baseline_id"] == "protected_wait_v1"
    assert len(record["delta"]["motives"]) == 6


# ── Option groups behave as the scenario describes ──────────────────────────

@pytest.mark.parametrize("option", [TORCH_CORRIDOR, IRON_GOLEM_SPAWN, SWING_GATE_BARRICADE])
def test_defensive_options_raise_safety_and_infrastructure_at_dusk(option):
    _, delta_n = _mean_delta(option, dusk_state())
    assert delta_n[SAFETY] > 0.0
    assert delta_n[INFRASTRUCTURE] > 0.0


def test_the_golem_spends_iron_not_sustainability():
    _, delta_n = _mean_delta(IRON_GOLEM_SPAWN, dusk_state())
    assert delta_n[SUSTAINABILITY] == 0.0


def test_reputation_first_raises_reputation():
    _, delta_n = _mean_delta(REPUTATION_FIRST, dusk_state())
    assert delta_n[REPUTATION] > 0.0


def test_discount_chain_raises_inventory_value_once_the_cure_lands():
    # Short of emeralds for the third book, where the cure's discount matters.
    _, delta_n = _mean_delta(DISCOUNT_CHAIN, _dusk(emeralds=2 * MISSION.base_book_price + 2))
    assert delta_n[INVENTORY] > 0.0


def test_trade_hotkeys_only_add_deadline_slack_and_pass_cds():
    delta_r, delta_n = _mean_delta(TRADE_MENU_HOTKEYS, dusk_state())
    assert delta_n[DEADLINE] > 0.0
    assert np.allclose(np.delete(delta_n, DEADLINE), 0.0, atol=1e-6)
    assert CDSGate().admit(delta_r, delta_n)


def test_archer_kite_exposes_the_player_at_the_perimeter():
    _, delta_n = _mean_delta(ARCHER_KITE, _night_state(hostiles=3))
    assert delta_n[SAFETY] < 0.0
