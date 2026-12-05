"""Tests for the server profile, the one file that differs between the free and the paid server."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from env.minecraft.server_profile import (
    DEFAULT_PROFILE_PATH,
    PROFILE_ENV,
    START_KIT_ITEMS,
    ServerProfile,
    give_commands,
    load_profile,
    profile_path,
    sync_online_mode,
)

ROOT = Path(__file__).resolve().parents[1]
FREE = dict(profile_id="free_local", host="127.0.0.1", port=25565, online_mode=False,
            bot_auth="offline", bot_username="subrep_bot")


def _write(tmp_path, **changes) -> Path:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(FREE | changes), encoding="utf-8")
    return path


def test_the_committed_profile_is_the_free_local_server():
    assert asdict(load_profile(DEFAULT_PROFILE_PATH)) == FREE


def test_a_paid_profile_with_a_microsoft_login_loads(tmp_path):
    profile = load_profile(_write(tmp_path, profile_id="paid", host="mc.example.org", online_mode=True,
                                  bot_auth="microsoft", bot_username="SubRepAgent"))
    assert profile.online_mode and profile.bot_auth == "microsoft"
    assert give_commands(profile)[0].startswith("/give SubRepAgent ")


@pytest.mark.parametrize("changes", [
    {"online_mode": True},
    {"bot_auth": "mojang"},
    {"bot_username": "ab"},
    {"bot_username": "bot; stop"},
    {"port": 0},
    {"port": True},
    {"host": ""},
    {"online_mode": "false"},
])
def test_invalid_profiles_are_refused(tmp_path, changes):
    with pytest.raises(ValueError):
        load_profile(_write(tmp_path, **changes))


def test_missing_or_unknown_fields_are_refused(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({k: v for k, v in FREE.items() if k != "host"} | {"rcon": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"missing \['host'\], unknown \['rcon'\]"):
        load_profile(path)


def test_the_environment_variable_picks_the_profile(tmp_path, monkeypatch):
    path = _write(tmp_path, profile_id="from_env")
    monkeypatch.setenv(PROFILE_ENV, str(path))
    assert profile_path() == path.resolve() and load_profile().profile_id == "from_env"


def test_give_commands_hand_the_start_kit_to_the_profiles_bot():
    commands = give_commands(ServerProfile(**FREE))
    assert commands == tuple(f"/give subrep_bot {item}" for item in START_KIT_ITEMS)


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_online_mode_is_synced_from_the_profile(tmp_path, ending):
    properties = tmp_path / "server.properties"
    properties.write_bytes(f"motd=x{ending}online-mode=false{ending}pvp=true{ending}".encode())
    paid = ServerProfile(**FREE | {"online_mode": True, "bot_auth": "microsoft"})
    assert sync_online_mode(properties, paid)
    assert properties.read_bytes() == f"motd=x{ending}online-mode=true{ending}pvp=true{ending}".encode()
    assert not sync_online_mode(properties, paid)


def test_online_mode_sync_refuses_an_ambiguous_file(tmp_path):
    properties = tmp_path / "server.properties"
    properties.write_text("motd=x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one online-mode"):
        sync_online_mode(properties, ServerProfile(**FREE))


def test_the_committed_server_properties_match_the_committed_profile(tmp_path):
    copy = tmp_path / "server.properties"
    copy.write_bytes((ROOT / "minecraft" / "server" / "server.properties").read_bytes())
    assert not sync_online_mode(copy, load_profile(DEFAULT_PROFILE_PATH))


def test_only_the_profile_names_the_bot_or_its_login_mode():
    """Switching servers must mean switching the profile, so no source file may repeat it."""
    sources = [
        path
        for pattern in ("env/minecraft/*.py", "minecraft/bot/*.js", "minecraft/setup_plugin/**/*.java",
                        "minecraft/server/*.py", "minecraft/server/*.sh", "minecraft/world/*")
        for path in ROOT.glob(pattern)
        if path.is_file()
    ]
    # The loader owns the profile's rules, and the protocol test writes its own
    # throwaway profile for a fake bot.
    sources = [path for path in sources if path.name not in {"server_profile.py", "test_protocol.js"}]
    assert any(path.name == "index.js" for path in sources) and any(path.suffix == ".java" for path in sources)
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in sources
        if any(tie in path.read_text(encoding="utf-8")
               for tie in (FREE["bot_username"], 'auth: "offline"', "online-mode"))
    ]
    assert offenders == []
