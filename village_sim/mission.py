"""
Village Defense & Trade mission and model parameters.

``VillageMission`` freezes the scenario: the night window, the delivery
contract, the protected villagers and the capacities used to normalise motive
features. ``VillageModelParams`` holds the simulator's dynamics constants
(spawn rates, damage, action durations). They are kept apart because the
mission is shared with the real-server adapter, while the parameters describe
only the simulator and are meant to be fitted against real-server rollouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

LOCATIONS = ("hall", "perimeter", "route", "settlement")


@dataclass(frozen=True)
class VillageMission:
    """Fixed scenario specification for one Village Defense & Trade night."""

    mission_id: str = "village_defense_trade_v1"
    dusk_tick: int = 12000
    sunrise_tick: int = 23000
    ticks_per_step: int = 100
    contract_value: float = 24.0
    book_value: float = 8.0
    protected_villagers: int = 4
    librarians: int = 2
    # The paper's "two librarians with favorable prices": three books cost 18
    # of the 20 starting emeralds, so a dusk delivery is possible but tight.
    base_book_price: int = 6
    route_steps: int = 6
    sprint_route_steps: int = 4
    coal_capacity: int = 8
    iron_block_capacity: int = 8
    food_item_value: float = 6.0
    food_item_capacity: int = 4
    golem_target: int = 2
    threat_cap: float = 10.0

    @property
    def night_steps(self) -> int:
        return (self.sunrise_tick - self.dusk_tick) // self.ticks_per_step

    @property
    def books_required(self) -> int:
        return int(-(-self.contract_value // self.book_value))


@dataclass(frozen=True)
class VillageModelParams:
    """Simulator dynamics constants, to be calibrated against real rollouts."""

    hostile_spawn_start_tick: int = 13000
    hostile_spawn_rate: float = 1.2
    # Villagers sleep indoors from sunset and, on Normal difficulty, zombies
    # cannot break doors, so hostile mobs only reach villagers when this is off
    # (Hard difficulty). Raiders break doors on Normal and always reach them.
    villagers_shelter_from_hostiles: bool = True
    hostile_villager_hit_chance: float = 0.3
    hostile_player_hit_chance: float = 0.2
    hostile_damage: float = 3.0
    # Fitted to the hostiles counted in the village box over five real nights:
    # with the spawn rate above, a golem kills about 0.1 a step and each hostile
    # leaves the box or despawns with chance 0.025 a step, which levels off at
    # the observed 10 or so (a golem kill rate from 0 to 0.1 fits equally well).
    golem_kill_chance: float = 0.1
    hostile_despawn_chance: float = 0.025
    patrol_encounter_chance: float = 0.04
    # Fitted to nine real night-road trials (31 route steps, departures from
    # tick 13200 to 18662). Mobs spawned on the dark fields outside the wall
    # reach the road as the night goes on: 1 hit in 8 steps before tick 13700
    # and 11 in 23 from tick 14500, so the hit chance rises linearly from the
    # hostile spawn start to its plateau. Hits average 7 HP through the start
    # armour (8.4 before it), a creeper's 20 included, and 2 of the 23 later
    # steps knocked the player back inside the wall.
    route_hit_chance: float = 0.45
    route_danger_ramp_ticks: int = 1500
    route_damage: float = 8.4
    route_pushback_chance: float = 0.09
    # Normal-difficulty raids: raiders per wave, and the mean hit of a raider
    # (pillager crossbow 4 HP, vindicator axe 13 HP) weighted by wave makeup.
    raiders_per_wave: tuple[int, ...] = field(default=(5, 6, 6, 9, 12))
    raider_hit_chance: float = 0.4
    raider_damage: float = 6.85
    # One arrow a shot; about three full-charge hits kill a zombie. To be fitted
    # to real perimeter shooting.
    archer_kill_chance: float = 0.3
    archer_bad_outcome_chance: float = 0.05
    archer_bad_outcome_damage: float = 4.0
    torch_light_gain: float = 0.06
    gate_wall_gain: float = 0.1
    # The server builds a golem within one step.
    golem_build_steps: int = 1
    # A zombie villager converts 3600 to 6000 ticks after the cure (Minecraft).
    cure_min_ticks: int = 3600
    cure_max_ticks: int = 6000
    # The cure gives the cured villager major (20 x 5) and minor (25) positive
    # gossip, 125 in all, times the book trade's 0.05 price multiplier: 6
    # emeralds off. The game keeps no other trace of it, so the cure itself
    # adds no reputation.
    cure_price_discount: int = 6
    cure_reputation_gain: float = 0.0
    # Each trade adds 2 trading gossip; times the 0.05 price multiplier and
    # divided by the price slope, that is 1/30 reputation a trade.
    cheap_trade_reputation_gain: float = 1.0 / 30.0
    trade_reputation_gain: float = 1.0 / 30.0
    hero_price_factor: float = 0.7
    hero_reputation_gain: float = 0.1
    reputation_price_slope: float = 3.0
    trade_steps: int = 2
    fast_trade_steps: int = 1
    # Standing and walking cost no hunger in the game (food stayed level over
    # 514 real steps); sprinting costs 0.1 exhaustion a block, about 25 blocks
    # a step, and 4 exhaustion is one food point.
    hunger_per_step: float = 0.0
    sprint_hunger_per_step: float = 0.625
    starvation_damage: float = 1.0
    regen_food_threshold: float = 18.0
    regen_per_step: float = 1.0

    @property
    def raid_waves(self) -> int:
        return len(self.raiders_per_wave)

    @property
    def raid_size(self) -> int:
        return sum(self.raiders_per_wave)

    def raiders_in_wave(self, waves_left: int) -> int:
        """Raiders in the wave that starts when ``waves_left`` waves remain."""
        return self.raiders_per_wave[self.raid_waves - waves_left]

    def raiders_to_come(self, waves_left: int) -> int:
        """Raiders in the waves after the current one."""
        return sum(self.raiders_per_wave[self.raid_waves - waves_left + 1:])
