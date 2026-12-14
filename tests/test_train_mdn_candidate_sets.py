from __future__ import annotations

import numpy as np
import torch

from generator.train_mdn_candidate_sets import train_mdn_from_candidate_set_directory


def _write_candidate_set(path, context_value: float) -> None:
    np.savez(
        path,
        context=np.array([context_value] * 8, dtype=np.float32),
        context_seed=42,
        candidate_skill_ids=np.array(["ppo_deterministic", "random"]),
        candidate_payoffs=np.array([1.7, 0.4], dtype=np.float32),
        candidate_motives=np.array([[0.8, 0.4], [0.1, 0.2]], dtype=np.float32),
        terminated_flags=np.array([True, True], dtype=np.bool_),
        behavior_probabilities=np.array([1.0, 0.25], dtype=np.float32),
        step_counts=np.array([10, 10], dtype=np.int32),
        stop_reasons=np.array(["terminated", "terminated"]),
    )


def test_train_mdn_from_candidate_set_directory_runs_and_saves_checkpoints(tmp_path):
    data_dir = tmp_path / "candidate_sets"
    data_dir.mkdir()
    _write_candidate_set(data_dir / "candidate_set_00001.npz", 0.1)
    _write_candidate_set(data_dir / "candidate_set_00002.npz", 0.2)

    result = train_mdn_from_candidate_set_directory(
        data_dir=data_dir,
        baseline_stats={"baseline_payoff": 0.0, "baseline_motives": (0.0, 0.0)},
        seed=0,
        device="cpu",
        policy_checkpoint_path=str(tmp_path / "mdn_policy_best.pth"),
        auxiliary_checkpoint_path=str(tmp_path / "mdn_auxiliary_best.pth"),
        skill_id_bucket_count=128,
        q_loss="huber",
        calibrate_auxiliary_q=True,
    )

    assert result["candidate_outcomes"] == 4
    assert (tmp_path / "mdn_policy_best.pth").exists()
    assert (tmp_path / "mdn_auxiliary_best.pth").exists()
    assert "loss" in result["policy"]
    assert result["auxiliary"]["best_val_loss"] >= 0.0
    assert result["auxiliary_target_normalization"]["enabled"] is True
    # Fit normalization on the training context only, excluding validation.
    assert result["auxiliary_target_normalization"]["count"] == 2
    assert result["auxiliary_q_calibration"]["enabled"] is True
    assert result["auxiliary_q_calibration"]["count"] == 4
    assert len(result["auxiliary_q_calibration"]["slope"]) == 2

    checkpoint = torch.load(tmp_path / "mdn_policy_best.pth", map_location="cpu")
    assert checkpoint["auxiliary_target_normalization"] == result["auxiliary_target_normalization"]
    assert checkpoint["auxiliary_q_calibration"] == result["auxiliary_q_calibration"]

    auxiliary_checkpoint = torch.load(tmp_path / "mdn_auxiliary_best.pth", map_location="cpu")
    assert auxiliary_checkpoint["config"]["q_loss"] == "huber"

    # Alpha is trained last: all auxiliary/shared/support tensors are preserved.
    assert checkpoint['config']['alpha_only'] is True
    assert checkpoint['training_protection']['freeze_trunk'] is True
    for name, value in auxiliary_checkpoint['model_state_dict'].items():
        if not name.startswith('distribution_head.'):
            assert torch.equal(value, checkpoint['model_state_dict'][name])

    # Exercise the public evaluator after saving and reloading the final model.
    from generator.evaluate_mdn_candidate_sets import evaluate_mdn_candidate_sets
    evaluation_dir = tmp_path / "evaluation"
    evaluation_dir.mkdir()
    _write_candidate_set(evaluation_dir / "fresh.npz", 0.9)
    evaluation = evaluate_mdn_candidate_sets(
        checkpoint_path=tmp_path / "mdn_policy_best.pth",
        data_dir=evaluation_dir,
        baseline_stats={"baseline_payoff": 0.0, "baseline_motives": (0.0, 0.0)},
        bootstrap_samples=0,
    )
    assert evaluation["contexts_evaluated"] == 1
    assert evaluation["q_target_normalization_enabled"] == 1
    assert evaluation["q_calibration_enabled"] == 1
    # Idle diagnostics are unavailable when no baseline candidate ID is supplied.
    unavailable_metrics = {
        "idle_selected_contexts",
        "idle_selection_rate",
        "nonidle_certified_records",
        "contexts_with_nonidle_certified",
    }
    for name, value in evaluation.items():
        if name in unavailable_metrics:
            assert np.isnan(value), name
        else:
            assert np.isfinite(value), name
