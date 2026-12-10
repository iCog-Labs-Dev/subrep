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
    '{UUID: [I; 9, 10, 11, 12], Pos: [35.5d, 64.0d, -5.5d], '
    'Health: 20.0f, VillagerData: {profession: "minecraft:farmer"}}'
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


def test_observe_reports_a_missing_delivery_chest(monkeypatch) -> None:
    class FakeManager:
        def send_command(self, command):
            pass

    monkeypatch.setattr("env.minecraft.digest._collect_batch", lambda manager, silence: [LIBRARIAN])
    monkeypatch.setattr(
        "env.minecraft.digest._probe_block",
        lambda manager, position: {"id": "minecraft:air", "items": []},
    )
    monkeypatch.setattr(
        "env.minecraft.digest._read_until",
        lambda manager, predicate, timeout: "[12:00:00 INFO]: The target block is not a block entity",
    )
    with pytest.raises(ValueError, match="delivery chest is missing"):
        observe(FakeManager())
