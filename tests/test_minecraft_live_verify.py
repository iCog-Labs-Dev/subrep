from __future__ import annotations

import pytest

from env.minecraft import live_verify


def test_night_verification_requires_sunrise_and_complete_log():
    live_verify._validate_night_result(
        ("night-run", 110, 23000, "failed", 12.5, 110)
    )

    with pytest.raises(RuntimeError, match="before sunrise"):
        live_verify._validate_night_result(
            ("early-run", 20, 14000, "failed", 2.5, 20)
        )
    with pytest.raises(RuntimeError, match="log has"):
        live_verify._validate_night_result(
            ("short-log", 110, 23000, "failed", 12.5, 109)
        )


def test_night_log_requires_contiguous_hundred_tick_waits():
    live_verify._validate_night_log(
        [
            {"action": "wait", "tick_before": 12000, "tick_after": 12100},
            {"action": "wait", "tick_before": 12100, "tick_after": 12200},
        ]
    )

    with pytest.raises(RuntimeError, match="exactly 100 ticks"):
        live_verify._validate_night_log(
            [{"action": "wait", "tick_before": 12000, "tick_after": 12101}]
        )
    with pytest.raises(RuntimeError, match="not contiguous"):
        live_verify._validate_night_log(
            [
                {"action": "wait", "tick_before": 12000, "tick_after": 12100},
                {"action": "wait", "tick_before": 12101, "tick_after": 12201},
            ]
        )
    with pytest.raises(RuntimeError, match="non-wait action"):
        live_verify._validate_night_log(
            [{"action": "deliver", "tick_before": 12000, "tick_after": 12100}]
        )


def test_live_verify_night_mode_reports_run_and_log(monkeypatch, capsys):
    monkeypatch.setattr(
        live_verify,
        "_night",
        lambda: ("night-run", 110, 23000, "failed", 12.5, 110),
    )

    assert live_verify.main(["--night"]) == 0
    output = capsys.readouterr().out
    assert "run_id=night-run" in output
    assert "final_tick=23000" in output
    assert "log_lines=110" in output
    assert "minecraft/logs/night-run.jsonl" in output
