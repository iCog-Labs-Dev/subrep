from __future__ import annotations

from pathlib import Path
import fcntl
import queue

import pytest

from env.minecraft.reset_manager import ResetManager, make_manifest, verify_snapshot


class FakeStdin:
    def write(self, value: str) -> None:
        return

    def flush(self) -> None:
        return


class FakeProcess:
    stdin = FakeStdin()
    stdout = object()

    def poll(self):
        return None


def test_non_allowlisted_command_is_rejected(tmp_path: Path) -> None:
    manager = ResetManager(tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json")
    manager._process = FakeProcess()
    with pytest.raises(ValueError, match="not allowlisted"):
        manager.send_command("say forbidden")


def test_tick_unfreeze_is_allowlisted(tmp_path: Path) -> None:
    manager = ResetManager(tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json")
    manager._process = FakeProcess()
    manager.send_command("tick unfreeze")


def test_tick_step_is_bounded_and_allowlisted(tmp_path: Path) -> None:
    manager = ResetManager(tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json")
    manager._process = FakeProcess()
    manager.send_command("tick step 100")
    with pytest.raises(ValueError, match="not allowlisted"):
        manager.send_command("tick step 101")
    with pytest.raises(ValueError, match="between 1 and 100"):
        manager.step_game_ticks(0)
    with pytest.raises(ValueError, match="between 1 and 100"):
        manager.step_game_ticks(101)


def test_dynamic_block_probe_commands_are_exact_allowlisted_strings(tmp_path: Path) -> None:
    manager = ResetManager(
        tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json"
    )
    manager._process = FakeProcess()
    manager.send_command("execute if block 52 64 -12 minecraft:oak_fence_gate")
    with pytest.raises(ValueError, match="not allowlisted"):
        manager.send_command("execute if block 52 64 -12 minecraft:diamond_block")


def test_query_game_tick_reads_server_clock(tmp_path: Path, monkeypatch) -> None:
    manager = ResetManager(tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json")
    manager._process = FakeProcess()
    monkeypatch.setattr(
        manager,
        "_read_until",
        lambda predicate, timeout: "The time is 12123",
    )
    assert manager.query_game_tick() == 12123


def test_query_world_seed_reads_server_seed(tmp_path: Path, monkeypatch) -> None:
    manager = ResetManager(
        tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json"
    )
    manager._process = FakeProcess()
    monkeypatch.setattr(
        manager,
        "_read_until",
        lambda predicate, timeout: "[Server thread/INFO]: Seed: [-123456789]",
    )
    assert manager.query_world_seed() == -123456789


def test_reset_selects_requested_snapshot(tmp_path: Path, monkeypatch) -> None:
    import env.minecraft.reset_manager as reset_manager_module

    server_dir = tmp_path / "server"
    snapshot_root = server_dir / "snapshots"
    manifest_root = tmp_path / "world"
    manager = ResetManager(
        server_dir,
        snapshot_root / "dusk_v1",
        manifest_root / "dusk_v1_snapshot_manifest.json",
    )
    verified = {}
    monkeypatch.setattr(
        reset_manager_module,
        "verify_snapshot",
        lambda snapshot, manifest: verified.update(
            snapshot=Path(snapshot), manifest=Path(manifest)
        ),
    )
    monkeypatch.setattr(
        reset_manager_module.shutil, "copytree", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(manager, "start", lambda: None)
    monkeypatch.setattr(manager, "send_command", lambda command: None)
    monkeypatch.setattr(
        manager, "_read_until", lambda predicate, timeout: "The time is 12000"
    )
    monkeypatch.setattr(manager, "_start_bot", lambda: None)

    manager.reset(snapshot_id="night_v2")

    assert verified == {
        "snapshot": snapshot_root / "night_v2",
        "manifest": manifest_root / "night_v2_snapshot_manifest.json",
    }


def test_reset_stops_server_when_setup_fails(tmp_path: Path, monkeypatch) -> None:
    import env.minecraft.reset_manager as reset_manager_module

    manager = ResetManager(
        tmp_path / "server",
        tmp_path / "snapshot",
        tmp_path / "manifest.json",
    )
    monkeypatch.setattr(reset_manager_module, "verify_snapshot", lambda *args: None)
    monkeypatch.setattr(
        reset_manager_module.shutil, "copytree", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        manager, "start", lambda: setattr(manager, "_process", FakeProcess())
    )
    monkeypatch.setattr(
        manager,
        "send_command",
        lambda command: (_ for _ in ()).throw(RuntimeError("setup failed")),
    )
    stopped = []
    monkeypatch.setattr(manager, "stop", lambda: stopped.append(True))

    with pytest.raises(RuntimeError, match="setup failed"):
        manager.reset()

    assert stopped == [True]


def test_snapshot_id_rejects_path_traversal(tmp_path: Path) -> None:
    manager = ResetManager(
        tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json"
    )
    with pytest.raises(ValueError, match="simple snapshot name"):
        manager.reset(snapshot_id="../outside")


def test_wait_for_game_tick_returns_measured_tick(tmp_path: Path, monkeypatch) -> None:
    manager = ResetManager(tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json")
    ticks = iter((12020, 12070, 12105))
    monkeypatch.setattr(manager, "query_game_tick", lambda timeout=30: next(ticks))
    assert manager.wait_for_game_tick(12100) == 12105


def test_step_game_ticks_waits_for_exact_target(tmp_path: Path, monkeypatch) -> None:
    manager = ResetManager(tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json")
    commands = []
    ticks = iter((12000, 12025, 12050, 12100))
    monkeypatch.setattr(manager, "send_command", commands.append)
    monkeypatch.setattr(manager, "query_game_tick", lambda timeout=30: next(ticks))
    assert manager.step_game_ticks(100) == 12100
    assert commands == ["tick step 100"]


def test_read_until_uses_queued_output_including_buffered_lines(tmp_path: Path) -> None:
    manager = ResetManager(tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json")
    manager._process = FakeProcess()
    output = queue.Queue()
    output.put("stale entity line\n")
    output.put("The time is 12000\n")
    manager._output_queue = output
    assert manager._read_until(lambda line: "The time is " in line, 1) == "The time is 12000\n"


def test_collect_output_stops_after_silence(tmp_path: Path) -> None:
    manager = ResetManager(tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json")
    manager._output_queue = queue.Queue()
    manager._output_queue.put("first\n")
    manager._output_queue.put("second\n")
    assert manager.collect_output(0.01) == ["first\n", "second\n"]


def test_manifest_verifies_and_detects_tampering(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    data_file = snapshot / "level.dat"
    data_file.write_bytes(b"stable snapshot")
    manifest = tmp_path / "manifest.json"
    make_manifest(snapshot, manifest)
    assert verify_snapshot(snapshot, manifest)[0] == 1
    data_file.write_bytes(b"tampered snapshot")
    with pytest.raises(ValueError, match="do not match"):
        verify_snapshot(snapshot, manifest)


def test_manifest_rejects_symlinked_snapshot_file(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (snapshot / "level.dat").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        make_manifest(snapshot, tmp_path / "manifest.json")


def test_manifest_rejects_traversal_entry(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "level.dat").write_bytes(b"stable")
    manifest = tmp_path / "manifest.json"
    make_manifest(snapshot, manifest)
    data = manifest.read_text(encoding="utf-8").replace('"level.dat"', '"../outside"')
    manifest.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe path"):
        verify_snapshot(snapshot, manifest)


def test_snapshot_directory_symlink_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    (target / "level.dat").write_bytes(b"stable")
    link = tmp_path / "snapshot"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        make_manifest(link, tmp_path / "manifest.json")


def test_reset_lock_rejects_concurrent_reset(tmp_path: Path) -> None:
    server = tmp_path / "server"
    server.mkdir()
    lock = server / ".subrep-reset.lock"
    held = lock.open("a+")
    fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        manager = ResetManager(server, tmp_path / "snapshot", tmp_path / "manifest.json")
        with pytest.raises(RuntimeError, match="already in progress"):
            manager.reset()
    finally:
        fcntl.flock(held.fileno(), fcntl.LOCK_UN)
        held.close()


def _fake_bot(monkeypatch, script: str) -> None:
    """Make the bot launch run a small Python script instead of node."""
    import subprocess
    import sys

    import env.minecraft.reset_manager as reset_manager_module

    real_popen = subprocess.Popen

    def popen(command, **kwargs):
        return real_popen([sys.executable, "-c", script], **kwargs)

    monkeypatch.setattr(reset_manager_module.subprocess, "Popen", popen)
    monkeypatch.setenv("SUBREP_BOT_TOKEN", "test-token")


def test_bot_exit_before_spawn_reports_its_output(tmp_path: Path, monkeypatch) -> None:
    _fake_bot(monkeypatch, "print('Error: listen EADDRINUSE 127.0.0.1:25566'); raise SystemExit(3)")
    manager = ResetManager(tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json")

    with pytest.raises(RuntimeError, match="exit code 3.*EADDRINUSE"):
        manager._start_bot()


def test_bot_output_after_spawn_is_drained(tmp_path: Path, monkeypatch) -> None:
    # More output than a pipe buffer holds: an undrained bot would block on write.
    _fake_bot(
        monkeypatch,
        "import sys\n"
        "print('Bot spawned at world spawn', flush=True)\n"
        "for index in range(20000):\n"
        "    print('line', index, 'x' * 40)\n"
        "print('last line', flush=True)\n",
    )
    manager = ResetManager(tmp_path / "server", tmp_path / "snapshot", tmp_path / "manifest.json")
    manager._start_bot()
    try:
        assert manager._bot_process.wait(timeout=30) == 0
    finally:
        manager._stop_bot()
