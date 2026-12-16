from __future__ import annotations

from numbers import Number
from typing import Any, Dict


class TelemetryError(ValueError):
    pass


def _position(value: Any) -> None:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or any(not isinstance(item, int) or isinstance(item, bool) for item in value)
    ):
        raise TelemetryError("position must be a list or tuple of 3 integers")


def _number(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Number):
        raise TelemetryError("{} must be a number".format(name))
    if value < 0 or value > 20:
        raise TelemetryError("{} must be between 0 and 20".format(name))


def _effects(value: Any) -> None:
    if not isinstance(value, list):
        raise TelemetryError("effects must be a list")
    for index, effect in enumerate(value):
        if not isinstance(effect, dict):
            raise TelemetryError("effects[{}] must be a dict".format(index))
        effect_id = effect.get("effect_id")
        amplifier = effect.get("amplifier")
        duration = effect.get("duration_ticks")
        if not isinstance(effect_id, str) or not effect_id.startswith("minecraft:"):
            raise TelemetryError(
                "effects[{}].effect_id must be namespaced".format(index)
            )
        if isinstance(amplifier, bool) or not isinstance(amplifier, int) or amplifier < 0:
            raise TelemetryError(
                "effects[{}].amplifier must be a non-negative integer".format(index)
            )
        if isinstance(duration, bool) or not isinstance(duration, int) or duration < 0:
            raise TelemetryError(
                "effects[{}].duration_ticks must be a non-negative integer".format(index)
            )


def _light_samples(value: Any) -> None:
    if not isinstance(value, list) or not value:
        raise TelemetryError("light_samples must be a non-empty list")
    for index, sample in enumerate(value):
        if not isinstance(sample, dict):
            raise TelemetryError("light_samples[{}] must be a dict".format(index))
        _position(sample.get("position"))
        light = sample.get("light")
        if isinstance(light, bool) or not isinstance(light, int) or not 0 <= light <= 15:
            raise TelemetryError(
                "light_samples[{}].light must be an integer from 0 to 15".format(index)
            )


def _inventory(value: Any) -> None:
    if not isinstance(value, list):
        raise TelemetryError("inventory must be a list")
    for index, entry in enumerate(value):
        if not isinstance(entry, dict):
            raise TelemetryError("inventory[{}] must be a dict".format(index))
        item_id = entry.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise TelemetryError(
                "inventory[{}].id must be a non-empty string".format(index)
            )
        count = entry.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise TelemetryError(
                "inventory[{}].count must be a non-negative integer".format(index)
            )


def _validate_payload(payload: Dict[str, Any]) -> None:
    for key in (
        "position",
        "health",
        "food",
        "armor",
        "deaths",
        "effects",
        "light_samples",
        "raid_active",
        "fast_trading",
        "pending_book_trade",
        "inventory",
    ):
        if key not in payload:
            raise TelemetryError("telemetry is missing {}".format(key))
    _position(payload["position"])
    _number(payload["health"], "health")
    _number(payload["food"], "food")
    armor = payload["armor"]
    if isinstance(armor, bool) or not isinstance(armor, Number) or armor < 0:
        raise TelemetryError("armor must be a non-negative number")
    deaths = payload["deaths"]
    if isinstance(deaths, bool) or not isinstance(deaths, int) or deaths < 0:
        raise TelemetryError("deaths must be a non-negative integer")
    _effects(payload["effects"])
    _light_samples(payload["light_samples"])
    if not isinstance(payload["raid_active"], bool):
        raise TelemetryError("raid_active must be a boolean")
    if not isinstance(payload["fast_trading"], bool):
        raise TelemetryError("fast_trading must be a boolean")
    if not isinstance(payload["pending_book_trade"], bool):
        raise TelemetryError("pending_book_trade must be a boolean")
    _inventory(payload["inventory"])


def validate_observation(observation: Any) -> Dict[str, Any]:
    if not isinstance(observation, dict):
        raise TelemetryError("observation must be a dict")
    if observation.get("status") != "ok":
        raise TelemetryError("observation status must be 'ok'")
    _validate_payload(observation)
    return observation


def validate_action_result(result: Any) -> Dict[str, Any]:
    if not isinstance(result, dict):
        raise TelemetryError("action result must be a dict")
    status = result.get("status")
    if status not in ("ok", "error"):
        raise TelemetryError("action result status must be 'ok' or 'error'")
    if status == "error":
        reason = result.get("reason")
        if not isinstance(reason, str) or not reason:
            raise TelemetryError("action result error requires a non-empty reason")
    else:
        _validate_payload(result)
    return result
