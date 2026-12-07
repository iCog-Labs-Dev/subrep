from __future__ import annotations

import collections
import hashlib
import json
import os
import queue
import re
import select
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from env.minecraft.server_profile import PROFILE_ENV, load_profile, profile_path, sync_online_mode


ANSI_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


ALLOWED_CONSOLE_COMMANDS = frozenset(
    {
        "stop",
        "tick freeze",
        "tick unfreeze",
        "time set 12000",
        "time query daytime",
        "seed",
        "save-all",
        "execute as @e run data get entity @s",
        "data get block 55 64 0",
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
        "data get block 32 64 0",
        "data get block 40 64 0",
    }
)
BLOCK_PROBE_POSITIONS = (
    ((32, 64, -8), "air"), ((32, 64, -7), "air"),
    ((32, 64, -6), "air"), ((32, 64, -5), "air"),
    ((32, 64, 5), "air"), ((32, 64, 6), "air"),
    ((32, 64, 7), "air"), ((32, 64, 8), "air"),
    ((48, 64, -8), "air"), ((48, 64, -7), "air"),
    ((48, 64, -6), "air"), ((48, 64, -5), "air"),
    ((48, 64, 5), "air"), ((48, 64, 6), "air"),
    ((48, 64, 7), "air"), ((48, 64, 8), "air"),
    ((48, 64, -1), "air"), ((48, 64, 0), "torch"),
    ((48, 64, 1), "air"), ((34, 64, -10), "air"),
    ((35, 64, -10), "air"), ((36, 64, -10), "torch"),
    ((44, 64, -10), "torch"), ((45, 64, -10), "air"),
    ((46, 64, -10), "air"), ((34, 64, 10), "air"),
    ((35, 64, 10), "air"), ((36, 64, 10), "torch"),
    ((44, 64, 10), "torch"), ((45, 64, 10), "air"),
    ((46, 64, 10), "air"), ((32, 64, 0), "torch"),
    ((40, 64, 0), "torch"),
)
BLOCK_PROBE_COMMANDS = frozenset(
    "execute if block {} {} {} minecraft:{} run say block_id=minecraft:{}".format(
        x, y, z, block_id, block_id
    )
    for (x, y, z), block_id in BLOCK_PROBE_POSITIONS
)
ALLOWED_CONSOLE_COMMANDS = ALLOWED_CONSOLE_COMMANDS | BLOCK_PROBE_COMMANDS

AREAS_PATH = Path(__file__).resolve().parents[2] / "minecraft" / "world" / "areas.json"
with AREAS_PATH.open(encoding="utf-8") as _areas_file:
    _areas = json.load(_areas_file)
_dynamic_probe_positions = tuple(
    dict.fromkeys(
        tuple(position)
        for group in (
            _areas["perimeter"]["gap_positions"],
            _areas["torch_positions"],
            [_areas["settlement"]["delivery_chest"]],
        )
        for position in group
    )
)
_torch_positions = {tuple(position) for position in _areas["torch_positions"]}
_closed_gate_positions = {
    tuple(position) for position in _areas["perimeter"]["closed_gate_positions"]
}
_chest_position = tuple(_areas["settlement"]["delivery_chest"])
_village_min = _areas["village_bounds"]["min"]
_village_size = [
    high - low for low, high in zip(_village_min, _areas["village_bounds"]["max"])
]
# The box only skips entities the digest drops anyway; players are read on
# their own because the bot walks outside the village to the settlement.
VILLAGE_ENTITY_COMMAND = (
    "execute as @e[type=!player,x={},y={},z={},dx={},dy={},dz={}] "
    "run data get entity @s".format(*_village_min, *_village_size)
)
PLAYER_ENTITY_COMMAND = "execute as @a run data get entity @s"
BLOCK_PROBE_POSITIONS = tuple(
    (
        position,
        "chest" if position == _chest_position else
        "oak_fence_gate" if position in _closed_gate_positions else "air",
    )
    for position in _dynamic_probe_positions
)
BLOCK_PROBE_IDS = ("air", "torch", "oak_fence_gate")
BLOCK_PROBE_COMMANDS = frozenset(
    "execute if block {} {} {} minecraft:{}".format(*position, block_id)
    for position in _dynamic_probe_positions
    if position != _chest_position
    for block_id in BLOCK_PROBE_IDS
)
# Bot output lines kept for error messages.
BOT_OUTPUT_LINES = 20
TICK_STEP_COMMANDS = frozenset(
    "tick step {}".format(ticks) for ticks in range(1, 101)
)
ALLOWED_CONSOLE_COMMANDS = frozenset(
    {
        "stop",
        "tick freeze",
        "tick unfreeze",
        "time set 12000",
        "time query daytime",
        "seed",
        "save-all",
        VILLAGE_ENTITY_COMMAND,
        PLAYER_ENTITY_COMMAND,
        "data get block {} {} {}".format(*_chest_position),
    }
) | BLOCK_PROBE_COMMANDS | TICK_STEP_COMMANDS

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SERVER_DIR = DEFAULT_ROOT / "minecraft" / "server"
DEFAULT_SNAPSHOT_DIR = DEFAULT_SERVER_DIR / "snapshots" / "dusk_v2"
DEFAULT_MANIFEST_PATH = DEFAULT_ROOT / "minecraft" / "world" / "dusk_v2_snapshot_manifest.json"
DEFAULT_BOT_DIR = DEFAULT_ROOT / "minecraft" / "bot"
DEFAULT_BOT_ENTRY = DEFAULT_BOT_DIR / "index.js"
TIME_READY_TIMEOUT = 120



def snapshot_hashes(snapshot_dir):
    """Return file hashes and their canonical top-level hash."""
    snapshot_dir = Path(snapshot_dir)
    if snapshot_dir.is_symlink():
        raise ValueError("snapshot directory must not be a symlink")
    snapshot_dir = snapshot_dir.resolve()
    if not snapshot_dir.is_dir():
        raise ValueError("snapshot directory does not exist: {}".format(snapshot_dir))

    files = {}
    for path in sorted(snapshot_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError("snapshot contains a symlink: {}".format(path))
        if not path.is_file() or path.name == "session.lock":
            continue
        relative_path = path.relative_to(snapshot_dir).as_posix()
        digest = hashlib.sha256()
        with path.open("rb") as snapshot_file:
            for chunk in iter(lambda: snapshot_file.read(1024 * 1024), b""):
                digest.update(chunk)
        files[relative_path] = digest.hexdigest()

    canonical = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return files, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_manifest(snapshot_dir, manifest_path):
    snapshot_dir = Path(snapshot_dir)
    manifest_path = Path(manifest_path).resolve()
    files, top_hash = snapshot_hashes(snapshot_dir)
    manifest = {
        "snapshot_name": snapshot_dir.name,
        "source_files": [
            "minecraft/world/dusk_v2_build_commands.txt",
            "minecraft/world/areas.json",
        ],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": files,
        "sha256": top_hash,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2, sort_keys=True)
        manifest_file.write("\n")


def verify_snapshot(snapshot_dir, manifest_path):
    snapshot_dir = Path(snapshot_dir).resolve()
    manifest_path = Path(manifest_path).resolve()
    try:
        with manifest_path.open(encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
    except (OSError, ValueError) as error:
        raise ValueError("snapshot manifest is unreadable: {}".format(error))

    if not isinstance(manifest, dict):
        raise ValueError("snapshot manifest must be a JSON object")
    if manifest.get("snapshot_name") != snapshot_dir.name:
        raise ValueError("snapshot manifest name does not match directory")
    expected_files = manifest.get("files")
    expected_hash = manifest.get("sha256")
    if not isinstance(expected_files, dict) or not isinstance(expected_hash, str):
        raise ValueError("snapshot manifest is missing files or sha256")

    if any(
        not isinstance(path, str)
        or Path(path).is_absolute()
        or ".." in Path(path).parts
        for path in expected_files
    ):
        raise ValueError("snapshot manifest contains an unsafe path")
    actual_files, actual_hash = snapshot_hashes(snapshot_dir)
    if actual_files != expected_files:
        missing = sorted(set(expected_files) - set(actual_files))
        extra = sorted(set(actual_files) - set(expected_files))
        mismatched = sorted(
            path
            for path in set(expected_files) & set(actual_files)
            if expected_files[path] != actual_files[path]
        )
        details = []
        if missing:
            details.append("missing: {}".format(", ".join(missing)))
        if extra:
            details.append("extra: {}".format(", ".join(extra)))
        if mismatched:
            details.append("mismatched: {}".format(", ".join(mismatched)))
        raise ValueError("snapshot files do not match ({})".format("; ".join(details)))
    if actual_hash != expected_hash:
        raise ValueError(
            "snapshot top-level SHA-256 mismatch: expected {}, got {}".format(
                expected_hash, actual_hash
            )
        )
    return len(actual_files), actual_hash


class ResetManager:
    def __init__(
        self,
        server_dir=DEFAULT_SERVER_DIR,
        snapshot_dir=DEFAULT_SNAPSHOT_DIR,
        manifest_path=DEFAULT_MANIFEST_PATH,
        bot_dir=DEFAULT_BOT_DIR,
        bot_entry=DEFAULT_BOT_ENTRY,
        server_profile=None,
    ):
        self.profile_path = profile_path(server_profile)
        self.profile = load_profile(self.profile_path)
        self.allowed_commands = ALLOWED_CONSOLE_COMMANDS
        self.server_dir = Path(server_dir).resolve()
        self.snapshot_dir = Path(snapshot_dir).resolve()
        self.manifest_path = Path(manifest_path).resolve()
        self.bot_dir = Path(bot_dir).resolve()
        self.bot_entry = Path(bot_entry).resolve()
        self.live_world_dir = self.server_dir / "world"
        try:
            self.live_world_dir.relative_to(self.server_dir)
        except ValueError:
            raise ValueError("live world directory must be inside server directory")
        if self.snapshot_dir == self.live_world_dir:
            raise ValueError("snapshot directory cannot equal live world directory")
        if self.live_world_dir.is_symlink():
            raise ValueError("live world directory must not be a symlink")
        self._process = None
        self._bot_process = None
        self._lock_file = None
        self._output_queue = None
        self._output_thread = None

    def send_command(self, cmd):
        if cmd not in self.allowed_commands:
            raise ValueError("command is not allowlisted: {!r}".format(cmd))
        if self._process is None or self._process.poll() is not None:
            raise RuntimeError("server process is not running")
        self._process.stdin.write(cmd + "\n")
        self._process.stdin.flush()

    def query_game_tick(self, timeout=30):
        self.send_command("time query daytime")
        line = self._read_until(lambda value: "The time is " in value, timeout)
        match = re.search(r"The time is (\d+)", line)
        if not match:
            raise RuntimeError("server returned an invalid game tick")
        return int(match.group(1))

    def query_world_seed(self, timeout=30):
        self.send_command("seed")
        line = self._read_until(
            lambda value: "Seed: [" in value,
            timeout,
        )
        match = re.search(r"Seed:\s*\[(-?\d+)\]", line)
        if not match:
            raise RuntimeError("server returned an invalid world seed")
        return int(match.group(1))

    def wait_for_game_tick(self, target_tick, timeout=30):
        if isinstance(target_tick, bool) or not isinstance(target_tick, int):
            raise ValueError("target_tick must be an integer")
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    "timed out waiting for game tick {}".format(target_tick)
                )
            tick = self.query_game_tick(timeout=remaining)
            if tick >= target_tick:
                return tick
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    def step_game_ticks(self, ticks, timeout=30):
        """Advance a frozen game by an exact number of server ticks."""
        if isinstance(ticks, bool) or not isinstance(ticks, int):
            raise ValueError("ticks must be an integer")
        if not 1 <= ticks <= 100:
            raise ValueError("ticks must be between 1 and 100")
        start_tick = self.query_game_tick(timeout=timeout)
        target_tick = start_tick + ticks
        self.send_command("tick step {}".format(ticks))
        # /tick step runs asynchronously and refreezes on the target tick.
        # Wait for the game clock to get there instead of issuing an
        # immediate freeze, which would cancel the remaining ticks.
        return self.wait_for_game_tick(target_tick, timeout=timeout)

    def _start_output_reader(self):
        output_queue = queue.Queue()
        self._output_queue = output_queue
        stdout = self._process.stdout

        def pump():
            try:
                for line in iter(stdout.readline, ""):
                    output_queue.put(line)
            finally:
                output_queue.put(None)

        self._output_thread = threading.Thread(
            target=pump,
            name="minecraft-server-output",
            daemon=True,
        )
        self._output_thread.start()

    def collect_output(self, silence_seconds):
        """Return all server output available before a quiet period."""
        if self._output_queue is None:
            raise RuntimeError("server output reader is not running")
        lines = []
        while True:
            try:
                line = self._output_queue.get(timeout=silence_seconds)
            except queue.Empty:
                return lines
            if line is None:
                raise RuntimeError("server exited while collecting output")
            lines.append(line)

    def _read_until(self, predicate, timeout):
        if self._process is None or self._process.stdout is None:
            raise RuntimeError("server process is not running")
        if self._output_queue is None:
            raise RuntimeError("server output reader is not running")
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                line = self._output_queue.get(timeout=remaining)
            except queue.Empty:
                break
            if line is None:
                if self._process.poll() is not None:
                    raise RuntimeError("server exited before expected output")
                break
            line = ANSI_PATTERN.sub("", line)
            if predicate(line):
                return line
        raise TimeoutError("timed out waiting for server output")

    def _start_bot(self):
        if self._bot_process is not None and self._bot_process.poll() is None:
            return
        token = os.environ.get("SUBREP_BOT_TOKEN")
        if not token:
            raise RuntimeError("SUBREP_BOT_TOKEN is required to start the bot")
        self._bot_process = subprocess.Popen(
            ["node", str(self.bot_entry)],
            cwd=str(self.bot_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=dict(os.environ, **{PROFILE_ENV: str(self.profile_path)}),
        )
        deadline = time.monotonic() + 60
        stdout = self._bot_process.stdout
        recent = collections.deque(maxlen=BOT_OUTPUT_LINES)
        while time.monotonic() < deadline:
            remaining = max(0.0, deadline - time.monotonic())
            ready, _, _ = select.select([stdout], [], [], remaining)
            if not ready:
                break
            line = stdout.readline()
            if line:
                recent.append(line.rstrip())
            if "Bot spawned at world spawn" in line:
                # Keep reading, or a full pipe would block the bot's next write.
                threading.Thread(
                    target=self._drain_bot_output, args=(stdout, recent), daemon=True
                ).start()
                return
            code = self._bot_process.poll()
            if code is not None:
                self._bot_process = None
                raise RuntimeError(
                    "bot exited before spawning (exit code {}): {}".format(
                        code, " | ".join(recent)
                    )
                )
        self._stop_bot()
        raise TimeoutError(
            "timed out waiting for bot spawn: {}".format(" | ".join(recent))
        )

    @staticmethod
    def _drain_bot_output(stdout, recent):
        for line in stdout:
            recent.append(line.rstrip())

    def _stop_bot(self):
        if self._bot_process is None:
            return
        if self._bot_process.poll() is None:
            self._bot_process.terminate()
            try:
                self._bot_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._bot_process.kill()
                self._bot_process.wait()
        self._bot_process = None

    def start(self):
        if self._process is not None and self._process.poll() is None:
            return
        sync_online_mode(self.server_dir / "server.properties", self.profile)
        self._process = subprocess.Popen(
            ["./start.sh"],
            cwd=str(self.server_dir),
            env=dict(os.environ, **{PROFILE_ENV: str(self.profile_path)}),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._start_output_reader()
        self._read_until(lambda line: "Done (" in line, 180)

    def stop(self):
        self._stop_bot()
        if self._process is None or self._process.poll() is not None:
            return
        self.send_command("stop")
        try:
            self._process.wait(timeout=90)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        finally:
            self._process = None

    def _snapshot_paths(self, snapshot_id):
        if snapshot_id is None:
            return self.snapshot_dir, self.manifest_path
        if (
            not isinstance(snapshot_id, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", snapshot_id) is None
        ):
            raise ValueError("snapshot_id must be a simple snapshot name")
        if (
            snapshot_id == self.snapshot_dir.name
            or (
                snapshot_id == "dusk_v2"
                and self.snapshot_dir.name != "dusk_v2"
            )
        ):
            return self.snapshot_dir, self.manifest_path
        return (
            self.snapshot_dir.parent / snapshot_id,
            self.manifest_path.parent / "{}_snapshot_manifest.json".format(snapshot_id),
        )

    def _cleanup_failed_reset(self):
        self._stop_bot()
        process = self._process
        if process is None or process.poll() is not None:
            self._process = None
            return
        try:
            self.stop()
        except (RuntimeError, TimeoutError, OSError):
            try:
                process.kill()
                process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self._process = None

    def reset(self, snapshot_id=None):
        snapshot_dir, manifest_path = self._snapshot_paths(snapshot_id)
        started_at = time.monotonic()
        lock_path = self.server_dir / ".subrep-reset.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_file = lock_path.open("a+")
        try:
            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self._lock_file.close()
            self._lock_file = None
            raise RuntimeError("another reset is already in progress") from error
        if self._process is not None and self._process.poll() is None:
            self.stop()
        try:
            verify_snapshot(snapshot_dir, manifest_path)
            if self.live_world_dir.is_symlink():
                raise ValueError("live world directory must not be a symlink")
            if self.live_world_dir.exists():
                shutil.rmtree(str(self.live_world_dir))
            shutil.copytree(
                str(snapshot_dir),
                str(self.live_world_dir),
                ignore=shutil.ignore_patterns("session.lock"),
                symlinks=False,
            )
            self.start()
            self.send_command("tick freeze")
            self.send_command("time set 12000")
            self.send_command("time query daytime")
            self._read_until(
                lambda line: "The time is 12000" in line,
                TIME_READY_TIMEOUT,
            )
            self._start_bot()
            duration = time.monotonic() - started_at
            print("Reset completed in {:.3f} seconds".format(duration))
            return duration
        except Exception:
            self._cleanup_failed_reset()
            raise
        finally:
            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
            self._lock_file.close()
            self._lock_file = None


def _option_value(arguments, name, default):
    if name not in arguments:
        return default
    index = arguments.index(name)
    if index + 1 >= len(arguments):
        raise ValueError("missing value for {}".format(name))
    return arguments[index + 1]


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        raise ValueError("expected make-manifest, verify, or reset")
    command = arguments.pop(0)
    if command in ("make-manifest", "verify"):
        if len(arguments) != 2:
            raise ValueError("{} requires snapshot_dir and manifest_path".format(command))
        snapshot_dir, manifest_path = arguments
        if command == "make-manifest":
            make_manifest(snapshot_dir, manifest_path)
            return 0
        count, top_hash = verify_snapshot(snapshot_dir, manifest_path)
        print("OK: {} files, top SHA-256 {}".format(count, top_hash))
        return 0
    if command == "reset":
        manager = ResetManager(
            server_dir=_option_value(arguments, "--server-dir", DEFAULT_SERVER_DIR),
            snapshot_dir=_option_value(arguments, "--snapshot-dir", DEFAULT_SNAPSHOT_DIR),
            manifest_path=_option_value(arguments, "--manifest-path", DEFAULT_MANIFEST_PATH),
        )
        manager.reset()
        return 0
    raise ValueError("unknown command: {}".format(command))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, TimeoutError, ValueError, OSError) as error:
        print("Error: {}".format(error), file=sys.stderr)
        sys.exit(1)
