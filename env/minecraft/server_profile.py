"""
The server profile: everything that differs between the free and the paid server.

One JSON file (``minecraft/server/profile.json`` by default, or the path in
``SUBREP_SERVER_PROFILE``) holds the server address, its login mode and the
bot's player name. The reset manager, the live checks, the bot and the start
state plugin all read it, so switching servers means switching this file.

The reset manager starts the server, sends it console commands and restores
worlds by copying files, so it must run on the server's own machine. A paid
server therefore has to be one whose process and files we control (a VPS,
for example), not a managed hosting panel.

A Microsoft account login never goes in the profile: the bot reads the account
from ``SUBREP_BOT_ACCOUNT`` and caches its token outside the repository.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

PROFILE_ENV = "SUBREP_SERVER_PROFILE"
DEFAULT_PROFILE_PATH = Path(__file__).resolve().parents[2] / "minecraft" / "server" / "profile.json"
BOT_AUTH_MODES = ("offline", "microsoft")
# Minecraft player names; the pattern also keeps the name safe inside console commands.
PLAYER_NAME_PATTERN = re.compile(r"[A-Za-z0-9_]{3,16}")
START_KIT_ITEMS = (
    'minecraft:splash_potion[minecraft:potion_contents={potion:"minecraft:weakness"}] 1',
    "minecraft:bow 1",
    "minecraft:arrow 8",
    "minecraft:stick 16",
    "minecraft:oak_fence_gate 4",
    "minecraft:carved_pumpkin 1",
)


@dataclass(frozen=True)
class ServerProfile:
    """One server setup: where it is, how players log in, and the bot's name."""

    profile_id: str
    host: str
    port: int
    online_mode: bool
    bot_auth: str
    bot_username: str

    def __post_init__(self) -> None:
        for name in ("profile_id", "host"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"profile {name} must be a non-empty string, got {value!r}")
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not 1 <= self.port <= 65535:
            raise ValueError(f"profile port must be an integer in 1..65535, got {self.port!r}")
        if not isinstance(self.online_mode, bool):
            raise ValueError(f"profile online_mode must be true or false, got {self.online_mode!r}")
        if self.bot_auth not in BOT_AUTH_MODES:
            raise ValueError(f"profile bot_auth must be one of {BOT_AUTH_MODES}, got {self.bot_auth!r}")
        if self.online_mode and self.bot_auth != "microsoft":
            raise ValueError("an online-mode server only accepts a bot with bot_auth 'microsoft'")
        if not isinstance(self.bot_username, str) or not PLAYER_NAME_PATTERN.fullmatch(self.bot_username):
            raise ValueError(
                f"profile bot_username must be 3-16 letters, digits or underscores, got {self.bot_username!r}"
            )


def profile_path(path: str | Path | None = None) -> Path:
    """The profile to use: ``path``, else ``SUBREP_SERVER_PROFILE``, else the default."""
    return Path(path or os.environ.get(PROFILE_ENV) or DEFAULT_PROFILE_PATH).resolve()


def load_profile(path: str | Path | None = None) -> ServerProfile:
    """Read and validate a profile, refusing unknown or missing fields."""
    path = profile_path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"profile {path} must be a JSON object")
    expected = set(ServerProfile.__dataclass_fields__)
    if set(data) != expected:
        raise ValueError(
            f"profile {path} fields differ: missing {sorted(expected - set(data))}, "
            f"unknown {sorted(set(data) - expected)}"
        )
    return ServerProfile(**data)


def give_commands(profile: ServerProfile) -> tuple[str, ...]:
    """Console commands that hand the bot the start kit the plugin does not give."""
    return tuple(f"/give {profile.bot_username} {item}" for item in START_KIT_ITEMS)


def sync_online_mode(server_properties: str | Path, profile: ServerProfile) -> bool:
    """Make ``online-mode`` in server.properties match the profile; True if it changed."""
    path = Path(server_properties)
    with path.open(encoding="utf-8", newline="") as handle:
        lines = handle.read().splitlines(keepends=True)
    wanted = f"online-mode={'true' if profile.online_mode else 'false'}"
    matches = [i for i, line in enumerate(lines) if line.strip().startswith("online-mode=")]
    if len(matches) != 1:
        raise ValueError(f"{path} must have exactly one online-mode line, found {len(matches)}")
    (index,) = matches
    if lines[index].strip() == wanted:
        return False
    ending = lines[index][len(lines[index].rstrip("\r\n")):]
    lines[index] = wanted + ending
    path.write_text("".join(lines), encoding="utf-8", newline="")
    return True
