from __future__ import annotations

import hashlib
import json

import pytest

from env.minecraft import areas
from env.minecraft.digest import (
    AREAS_PATH,
    _digest_payload,
    _entity_from_line,
    _probe_block,
    canonical_digest_payload,
    digest_for,
    observe,
)
from env.minecraft.reset_manager import (
    ALLOWED_CONSOLE_COMMANDS,
    PLAYER_ENTITY_COMMAND,
    VILLAGE_ENTITY_COMMAND,
)


LIBRARIAN = (
    '[12:00:00 INFO]: Librarian has the following entity data: '
    '{UUID: [I; 1, 2, 3, 4], Pos: [39.0d, 64.0d, 0.0d], Health: 20.0f, '
    'VillagerData: {profession: "minecraft:librarian"}, Offers: {}, '
    'Gossips: []}'
)
FARMER = (
    '[12:00:00 INFO]: Farmer has the following entity data: '
    '{UUID: [I; 5, 6, 7, 8], Pos: [41.0d, 64.0d, 2.0d], Health: 20.0f, '
    'VillagerData: {profession: "minecraft:farmer"}, Offers: {}, '
    'Gossips: []}'
)
ZOMBIE = (
    '[12:00:00 INFO]: Zombie Villager has the following entity data: '
    '{UUID: [I; 9, 10, 11, 12], Pos: [40.5d, 64.0d, 7.5d], '
    'Health: 20.0f, ConversionTime: -1, VillagerData: {profession: "minecraft:farmer"}}'
)
STICK = (
    '[12:00:00 INFO]: Stick has the following entity data: '
    '{Item: {id: "minecraft:stick", count: 1}, Health: 5s, '
    'UUID: [I; 13, 14, 15, 16], Pos: [9.5d, 89.0d, -15.0d]}'
)


def _observation():
    with AREAS_PATH.open(encoding="utf-8") as file:
        gaps = [tuple(item) for item in json.load(file)["perimeter"]["gap_positions"]]
    blocks = {position: {"id": "air", "items": []} for position in gaps}
    blocks.update(
        {
            (32, 64, 0): {"id": "torch", "items": []},
            (40, 64, 0): {"id": "torch", "items": []},
            areas.delivery_chest(): {"id": "minecraft:chest", "items": []},
        }
    )
    return {
        "tick": 12000,
        "entities": [
            _entity_from_line(line) for line in [LIBRARIAN, FARMER, ZOMBIE, STICK]
        ],
        "blocks": blocks,
    }


def test_digest_is_deterministic() -> None:
    observation = _observation()
    assert digest_for(observation) == digest_for(observation)


def test_digest_uses_sorted_compact_canonical_json() -> None:
    observation = _observation()
    canonical = canonical_digest_payload(observation)
    assert canonical == json.dumps(
        json.loads(canonical), sort_keys=True, separators=(",", ":")
    )
    assert digest_for(observation) == hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def test_digest_changes_when_a_covered_field_changes() -> None:
    observation = _observation()
    original = digest_for(observation)
    observation["tick"] = 12001
    assert digest_for(observation) != original


def test_real_entity_lines_are_categorized() -> None:
    observation = _observation()
    digest = digest_for(observation)
    assert digest
    assert [entity["profession"] for entity in observation["entities"][:2]] == [
        "minecraft:librarian",
        "minecraft:farmer",
    ]
    assert observation["entities"][2]["health"] == 20.0
    assert observation["entities"][3]["health"] is None


def test_a_zombie_villager_with_a_librarians_offers_is_still_the_zombie() -> None:
    observation = _observation()
    librarian_zombie = ZOMBIE.replace('"minecraft:farmer"}}', '"minecraft:librarian"}, Offers: {Recipes: []}}')
    observation["entities"][2] = _entity_from_line(librarian_zombie)
    payload = _digest_payload(observation)
    assert payload["zombie"]["present"] and payload["zombie"]["profession"] == "minecraft:librarian"
    assert "9,10,11,12" not in {villager["uuid"] for villager in payload["villagers"]}


def test_the_zombie_villagers_cure_timer_is_read_and_required() -> None:
    observation = _observation()
    assert _digest_payload(observation)["zombie"]["conversion_time"] == -1
    curing = _entity_from_line(ZOMBIE.replace("ConversionTime: -1", "ConversionTime: 4321"))
    observation["entities"][2] = curing
    assert _digest_payload(observation)["zombie"]["conversion_time"] == 4321
    observation["entities"][2] = _entity_from_line(ZOMBIE.replace("ConversionTime: -1, ", ""))
    with pytest.raises(ValueError, match="ConversionTime"):
        _digest_payload(observation)


def test_a_zombie_villager_away_from_the_cage_is_a_hostile() -> None:
    observation = _observation()
    observation["entities"][2] = _entity_from_line(ZOMBIE.replace("40.5d, 64.0d, 7.5d", "60.5d, 64.0d, 0.5d"))
    payload = _digest_payload(observation)
    assert payload["zombie"] == {"present": False}
    assert payload["hostile_count"] == 1


def test_block_probe_recognizes_torch_added_to_an_empty_spot(monkeypatch) -> None:
    class FakeManager:
        def __init__(self):
            self.commands = []

        def send_command(self, command):
            self.commands.append(command)

    responses = iter(("Test failed", "Test passed"))
    monkeypatch.setattr(
        "env.minecraft.digest._read_until",
        lambda manager, predicate, timeout: next(responses),
    )
    manager = FakeManager()
    position = areas.torch_positions()[0]

    block = _probe_block(manager, position)

    assert block == {"id": "minecraft:torch", "items": []}
    assert manager.commands == [
        "execute if block {} {} {} minecraft:air".format(*position),
        "execute if block {} {} {} minecraft:torch".format(*position),
    ]


def test_digest_counts_hostiles_and_raiders_in_village_bounds() -> None:
    observation = _observation()
    observation["entities"].extend(
        [
            _entity_from_line(
                '[12:00:00 INFO]: Skeleton has the following entity data: '
                '{id: "minecraft:skeleton", UUID: [I; 1, 0, 0, 1], '
                'Pos: [62.0d, 64.0d, 0.0d], Health: 20.0f}'
            ),
            _entity_from_line(
                '[12:00:00 INFO]: Pillager has the following entity data: '
                '{id: "minecraft:pillager", UUID: [I; 1, 0, 0, 2], '
                'Pos: [63.0d, 64.0d, 0.0d], Health: 20.0f}'
            ),
            _entity_from_line(
                '[12:00:00 INFO]: Zombie has the following entity data: '
                '{id: "minecraft:zombie", UUID: [I; 1, 0, 0, 3], '
                'Pos: [33.0d, 64.0d, 0.0d], Health: 20.0f}'
            ),
        ]
    )

    payload = _digest_payload(observation, {"raid_active": True})

    assert payload["hostile_count"] == 1
    assert payload["raider_count"] == 1
    assert payload["raid_active"] is True


PLAYER = (
    '[12:00:00 INFO]: subrep_bot has the following entity data: '
    '{UUID: [I; 17, 18, 19, 20], Pos: [96.5d, 64.0d, 0.5d], Health: 20.0f, '
    'foodLevel: 20}'
)
TIME_MARKER = "[12:00:00 INFO]: The time is 12000"
EMPTY_CHEST = (
    "[12:00:00 INFO]: 155, 64, 0 has the following block data: "
    '{id: "minecraft:chest", Items: []}'
)


class _ConsoleManager:
    """Answers each read with its scripted lines, as the server console does."""

    def __init__(self, replies):
        self.commands = []
        self.replies = list(replies)

    def send_command(self, command):
        self.commands.append(command)

    def _read_until(self, predicate, timeout):
        for line in self.replies.pop(0):
            if predicate(line):
                return line
        raise TimeoutError("no matching line")

    def query_game_tick(self):
        return 12000


def _skip_block_probes(monkeypatch) -> None:
    monkeypatch.setattr(
        "env.minecraft.digest._probe_block",
        lambda manager, position: {"id": "minecraft:air", "items": []},
    )


def test_observe_reads_village_entities_and_players_until_the_end_marker(
    monkeypatch,
) -> None:
    _skip_block_probes(monkeypatch)
    manager = _ConsoleManager(
        [[LIBRARIAN, PLAYER, TIME_MARKER, FARMER], [EMPTY_CHEST]]
    )

    observation = observe(manager)

    assert manager.commands[:3] == [
        VILLAGE_ENTITY_COMMAND,
        PLAYER_ENTITY_COMMAND,
        "time query daytime",
    ]
    assert observation["entities"] == [
        _entity_from_line(LIBRARIAN),
        _entity_from_line(PLAYER),
    ]


def test_observe_fails_when_the_end_marker_never_arrives(monkeypatch) -> None:
    _skip_block_probes(monkeypatch)
    manager = _ConsoleManager([[LIBRARIAN, PLAYER]])

    with pytest.raises(TimeoutError, match="observation output"):
        observe(manager)


def test_village_entity_command_covers_the_village_bounds() -> None:
    with AREAS_PATH.open(encoding="utf-8") as file:
        bounds = json.load(file)["village_bounds"]
    low, high = bounds["min"], bounds["max"]

    assert VILLAGE_ENTITY_COMMAND == (
        "execute as @e[type=!player,x={},y={},z={},dx={},dy={},dz={}] "
        "run data get entity @s".format(
            *low, high[0] - low[0], high[1] - low[1], high[2] - low[2]
        )
    )
    assert VILLAGE_ENTITY_COMMAND in ALLOWED_CONSOLE_COMMANDS
    assert PLAYER_ENTITY_COMMAND in ALLOWED_CONSOLE_COMMANDS
    assert "execute as @e run data get entity @s" not in ALLOWED_CONSOLE_COMMANDS


def test_observe_reports_a_missing_delivery_chest(monkeypatch) -> None:
    _skip_block_probes(monkeypatch)
    manager = _ConsoleManager(
        [
            [LIBRARIAN, TIME_MARKER],
            ["[12:00:00 INFO]: The target block is not a block entity"],
        ]
    )
    with pytest.raises(ValueError, match="delivery chest is missing"):
        observe(manager)
