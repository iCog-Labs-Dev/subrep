from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
import re

from env.minecraft.reset_manager import (
    BLOCK_PROBE_POSITIONS as RESET_BLOCK_PROBE_POSITIONS,
    PLAYER_ENTITY_COMMAND,
    VILLAGE_ENTITY_COMMAND,
)


ROOT = Path(__file__).resolve().parents[2]
AREAS_PATH = ROOT / "minecraft" / "world" / "areas.json"
TORCH_POSITIONS = (
    (40, 64, 0),
    (36, 64, -10),
    (44, 64, -10),
    (36, 64, 10),
    (44, 64, 10),
    (32, 64, 0),
    (48, 64, 0),
)
GAP_COMMANDS = (
    "data get block 32 64 -8",
    "data get block 32 64 -7",
    "data get block 32 64 -6",
    "data get block 32 64 -5",
    "data get block 32 64 5",
    "data get block 32 64 6",
    "data get block 32 64 7",
    "data get block 32 64 8",
    "data get block 48 64 -8",
    "data get block 48 64 -7",
    "data get block 48 64 -6",
    "data get block 48 64 -5",
    "data get block 48 64 5",
    "data get block 48 64 6",
    "data get block 48 64 7",
    "data get block 48 64 8",
    "data get block 48 64 -1",
    "data get block 48 64 0",
    "data get block 48 64 1",
    "data get block 34 64 -10",
    "data get block 35 64 -10",
    "data get block 36 64 -10",
    "data get block 44 64 -10",
    "data get block 45 64 -10",
    "data get block 46 64 -10",
    "data get block 34 64 10",
    "data get block 35 64 10",
    "data get block 36 64 10",
    "data get block 44 64 10",
    "data get block 45 64 10",
    "data get block 46 64 10",
)
FIXED_BLOCK_COMMANDS = (
    "data get block 32 64 0",
    "data get block 40 64 0",
    "data get block 55 64 0",
)
HOSTILE_TYPES = frozenset(
    {
        "zombie",
        "skeleton",
        "spider",
        "creeper",
        "enderman",
        "witch",
        "slime",
        "cave_spider",
        "drowned",
        "husk",
        "stray",
        "phantom",
        "blaze",
        "bogged",
        "breeze",
        "elder_guardian",
        "endermite",
        "ghast",
        "guardian",
        "shulker",
        "vex",
        "warden",
        "wither",
        "wither_skeleton",
        "magma_cube",
        "silverfish",
        "zombie_pigman",
        "zombified_piglin",
        "piglin_brute",
        "hoglin",
        "zoglin",
    }
)
RAIDER_TYPES = frozenset(
    {"pillager", "vindicator", "evoker", "ravager", "illusioner"}
)
UUID_PATTERN = re.compile(r"UUID:\s*\[I;\s*([^\]]+)\]")
NUMBER = r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
HEALTH_PATTERN = re.compile(r"Health:\s*(" + NUMBER + r")f")
FOOD_PATTERN = re.compile(r"foodLevel:\s*(\d+)")
POSITION_PATTERN = re.compile(
    r"Pos:\s*\[\s*("
    + NUMBER
    + r")d,\s*("
    + NUMBER
    + r")d,\s*("
    + NUMBER
    + r")d\s*\]"
)
PROFESSION_PATTERN = re.compile(r'profession:\s*"(minecraft:[^"]+)"')
# Ticks until a zombie villager under a cure converts; -1 when none is under way.
CONVERSION_TIME_PATTERN = re.compile(r"ConversionTime:\s*(-?\d+)")
BLOCK_PATTERN = re.compile(r"has the following block data:\s*(\{.*\})")
BLOCK_ID_PATTERN = re.compile(r'id:\s*"(minecraft:[^"]+)"')
PROBED_BLOCK_ID_PATTERN = re.compile(r"block_id=(minecraft:[a-z0-9_]+)")
ITEM_PATTERN = re.compile(
    r'\{[^}]*?id:\s*"(minecraft:[^"]+)"\s*,\s*count:\s*(\d+)'
)
ANSI_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ENTITY_ID_PATTERN = re.compile(r'id:\s*"(minecraft:[a-z0-9_]+)"')
# The console answers commands in order, so this query's reply marks the end
# of the entity output and the read need not wait for a quiet period.
ENTITY_READ_END_COMMAND = "time query daytime"
ENTITY_READ_END_MARKER = "The time is "
ENTITY_READ_TIMEOUT = 30


def _areas():
    with AREAS_PATH.open(encoding="utf-8") as areas_file:
        return json.load(areas_file)


_AREA_DATA = _areas()
TORCH_POSITIONS = tuple(tuple(item) for item in _AREA_DATA["torch_positions"])
GAP_POSITIONS = tuple(tuple(item) for item in _AREA_DATA["perimeter"]["gap_positions"])
LIGHT_SAMPLE_POSITIONS = tuple(
    tuple(item) for item in _AREA_DATA["light_sample_positions"]
)
CHEST_POSITION = tuple(_AREA_DATA["settlement"]["delivery_chest"])
VILLAGE_BOUNDS = _AREA_DATA["village_bounds"]
# Only the caged zombie villager is the cure target. One that spawns at
# night elsewhere in the village is a hostile like any other zombie.
ZOMBIE_CAGE = tuple(_AREA_DATA["zombie_villager"]["position"])
ZOMBIE_CAGE_RADIUS = 2.0
BLOCK_PROBE_POSITIONS = tuple(
    (
        position,
        "air" if position in TORCH_POSITIONS else block_id,
    )
    for position, block_id in RESET_BLOCK_PROBE_POSITIONS
)


def _read_until(manager, predicate, timeout):
    try:
        line = manager._read_until(predicate, timeout)
    except TimeoutError as error:
        raise TimeoutError("timed out waiting for observation output") from error
    return ANSI_PATTERN.sub("", line)


def _read_entity_output(manager):
    for command in (
        VILLAGE_ENTITY_COMMAND,
        PLAYER_ENTITY_COMMAND,
        ENTITY_READ_END_COMMAND,
    ):
        manager.send_command(command)
    lines = []

    def collect_until_marker(line):
        if ENTITY_READ_END_MARKER in line:
            return True
        lines.append(line)
        return False

    _read_until(manager, collect_until_marker, ENTITY_READ_TIMEOUT)
    return lines


def _entity_from_line(line):
    line = ANSI_PATTERN.sub("", line)
    line = " ".join(line.split())
    marker = " has the following entity data:"
    if marker not in line:
        raise ValueError("unparseable entity observation: {}".format(line.rstrip()))
    prefix = line.split(marker, 1)[0]
    recognized_types = (
        {"player", "villager", "zombie_villager", "iron_golem"}
        | HOSTILE_TYPES
        | RAIDER_TYPES
    )
    entity_type = None
    for entity_id in ENTITY_ID_PATTERN.finditer(line):
        candidate = entity_id.group(1).split(":", 1)[1].lower()
        if candidate in recognized_types:
            entity_type = candidate
            break
    if entity_type is None:
        entity_type = re.sub(
            r"^.*?\]:\s*", "", prefix
        ).strip().lower().replace(" ", "_")
    if not entity_type:
        raise ValueError("entity display name is missing: {}".format(line.rstrip()))
    uuid_match = UUID_PATTERN.search(line)
    health_match = HEALTH_PATTERN.search(line)
    food_match = FOOD_PATTERN.search(line)
    position_match = POSITION_PATTERN.search(line)
    if not uuid_match:
        raise ValueError("entity observation is missing UUID: {}".format(line.rstrip()))
    if not position_match:
        raise ValueError("entity observation is missing Pos: {}".format(line.rstrip()))
    uuid_parts = [part.strip() for part in uuid_match.group(1).split(",")]
    if len(uuid_parts) != 4 or any(
        re.fullmatch(r"-?\d+", part) is None for part in uuid_parts
    ):
        raise ValueError("entity observation has invalid UUID: {}".format(line.rstrip()))
    profession_match = PROFESSION_PATTERN.search(line)
    conversion_match = CONVERSION_TIME_PATTERN.search(line)
    return {
        "type": entity_type,
        "uuid": ",".join(uuid_parts),
        "health": float(health_match.group(1)) if health_match else None,
        "food": int(food_match.group(1)) if food_match else None,
        "pos": [float(value) for value in position_match.groups()],
        "profession": profession_match.group(1) if profession_match else None,
        "conversion_time": int(conversion_match.group(1)) if conversion_match else None,
        "has_villager_data": "VillagerData:" in line,
        "has_offers": "Offers:" in line,
        "has_gossips": "Gossips:" in line,
    }


def _entity_lines(lines):
    records = []
    current = []
    for line in lines:
        if " has the following entity data:" in line:
            if current:
                records.append(" ".join(current))
            current = [line.rstrip()]
        elif current:
            current.append(line.rstrip())
    if current:
        records.append(" ".join(current))
    return records


def _block_from_line(line, position, chest=False):
    match = BLOCK_PATTERN.search(line)
    if not match:
        raise ValueError("unparseable block observation at {}".format(position))
    block_id = BLOCK_ID_PATTERN.search(match.group(1))
    if not block_id:
        raise ValueError("block observation is missing id at {}".format(position))
    items = []
    if chest:
        if "Items: []" not in match.group(1):
            items = [
                {"id": item.group(1), "count": int(item.group(2))}
                for item in ITEM_PATTERN.finditer(match.group(1))
            ]
            if not items:
                raise ValueError("chest Items cannot be parsed at {}".format(position))
    return {"id": block_id.group(1), "items": items}


def _probe_block(manager, position):
    if position in GAP_POSITIONS:
        candidates = ("air", "oak_fence_gate")
    elif position in TORCH_POSITIONS:
        candidates = ("air", "torch")
    else:
        candidates = ("air", "torch", "oak_fence_gate")
    for candidate in candidates:
        command = "execute if block {} {} {} minecraft:{}".format(
            *position, candidate
        )
        manager.send_command(command)
        line = _read_until(
            manager,
            lambda value: "Test passed" in value or "Test failed" in value,
            30,
        )
        if "Test passed" in line:
            return {"id": "minecraft:" + candidate, "items": []}
    raise ValueError("unrecognized block at {}".format(position))


def observe(manager):
    entity_records = _entity_lines(_read_entity_output(manager))
    if not entity_records:
        raise ValueError("entity observation returned no entities")
    entities = [_entity_from_line(line) for line in entity_records]

    block_observations = {}
    probe_ids = dict(BLOCK_PROBE_POSITIONS)
    for position in probe_ids:
        if position == CHEST_POSITION:
            continue
        block_observations[position] = _probe_block(manager, position)
    manager.send_command("data get block {} {} {}".format(*CHEST_POSITION))
    line = _read_until(
        manager,
        lambda value: "has the following block data:" in value or "is not a block entity" in value,
        30,
    )
    if "is not a block entity" in line:
        raise ValueError("the delivery chest is missing at {}".format(CHEST_POSITION))
    block_observations[CHEST_POSITION] = _block_from_line(
        line, CHEST_POSITION, chest=True
    )

    tick = manager.query_game_tick()
    return {"tick": tick, "entities": entities, "blocks": block_observations}


def _digest_payload(observation, bot_observation=None):
    villagers = []
    zombie = None
    golem_count = 0
    hostile_count = 0
    raider_count = 0
    other_entities = []
    for entity in observation["entities"]:
        entity_type = entity["type"].lower().replace("minecraft:", "")
        position = [math.floor(value) for value in entity["pos"]]
        if not (
            VILLAGE_BOUNDS["min"][0] <= position[0] <= VILLAGE_BOUNDS["max"][0]
            and VILLAGE_BOUNDS["min"][1] <= position[1] <= VILLAGE_BOUNDS["max"][1]
            and VILLAGE_BOUNDS["min"][2] <= position[2] <= VILLAGE_BOUNDS["max"][2]
        ) and entity_type != "player":
            continue
        is_zombie_villager = entity_type == "zombie_villager"
        if is_zombie_villager and math.dist(position, ZOMBIE_CAGE) > ZOMBIE_CAGE_RADIUS:
            hostile_count += 1
            continue
        # A zombie villager keeps the villager data and offers it had before.
        is_villager = not is_zombie_villager and entity["has_villager_data"] and (
            entity["has_offers"] or entity["has_gossips"]
        )
        if is_villager or is_zombie_villager:
            if entity["health"] is None or entity["profession"] is None:
                raise ValueError(
                    "{} observation is missing health or profession".format(
                        entity["type"]
                    )
                )
        if is_villager:
            villagers.append(
                {
                    "uuid": entity["uuid"],
                    "alive": entity["health"] > 0,
                    "health": round(entity["health"], 2),
                    "pos": position,
                    "profession": entity["profession"],
                }
            )
        elif is_zombie_villager:
            if entity["conversion_time"] is None:
                raise ValueError("zombie_villager observation is missing ConversionTime")
            zombie = {
                "present": True,
                "uuid": entity["uuid"],
                "health": round(entity["health"], 2),
                "pos": position,
                "profession": entity["profession"],
                "conversion_time": entity["conversion_time"],
            }
        elif entity_type == "iron_golem":
            golem_count += 1
        elif entity_type in HOSTILE_TYPES:
            hostile_count += 1
        elif entity_type in RAIDER_TYPES:
            raider_count += 1
        else:
            other_entities.append(entity_type)

    blocks = observation["blocks"]
    player = next(
        (
            {
                "health": round(entity["health"], 2),
                "food": entity.get("food"),
                "pos": [math.floor(value) for value in entity["pos"]],
            }
            for entity in observation["entities"]
            if entity["type"].lower().replace("minecraft:", "") == "player"
        ),
        None,
    )
    light_samples = {
        "{},{},{}".format(*position): blocks[position]["id"]
        for position in LIGHT_SAMPLE_POSITIONS
        if position in blocks
    }
    wall_gaps = {
        "{},{},{}".format(*position): blocks[position]["id"]
        for position in GAP_POSITIONS
        if position in blocks
    }
    chest = blocks.get(CHEST_POSITION)
    if chest is None:
        raise ValueError("delivery chest observation is missing")
    result = {
        "tick": int(observation["tick"]),
        "player": player,
        "villagers": sorted(villagers, key=lambda value: value["uuid"]),
        "zombie": zombie if zombie is not None else {"present": False},
        "golem_count": golem_count,
        "hostile_count": hostile_count,
        "raider_count": raider_count,
        "other_entities": sorted(other_entities),
        "raid_active": (
            bot_observation["raid_active"]
            if bot_observation is not None
            else bool(observation.get("raid_active", False))
        ),
        "light_samples": light_samples,
        "wall_gaps": wall_gaps,
        "chest": {"id": chest["id"], "items": chest["items"]},
    }
    return result


def canonical_digest_payload(observation, bot_observation=None):
    payload = _digest_payload(observation, bot_observation)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def digest_for(observation, bot_observation=None):
    canonical = canonical_digest_payload(observation, bot_observation)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
