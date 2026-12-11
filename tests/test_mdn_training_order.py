"""Regression coverage for alpha-last training and seeded record ordering."""

import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from generator.mdn import MotiveDecompositionNetwork
from generator.mdn_auxiliary_trainer import MDNAuxiliaryTrainer
from generator.mdn_trainer import MDNTrainer, MDNTrainerConfig
from generator.train_mdn_candidate_sets import train_mdn_from_candidate_set_directory
from generator.train_mdn_probability_aware_logs import (
    train_mdn_from_probability_aware_logs,
)
from tests.test_mdn_trainer import _decision_record
from tests.test_probability_aware_logs import _log_record
from tests.test_train_mdn_candidate_sets import _write_candidate_set
from utils.mdn_checkpoint_loader import load_mdn_checkpoint
from utils.probability_aware_logs import save_probability_aware_log


def assert_alpha_last(policy_path: Path, auxiliary_path: Path) -> dict:
    policy = torch.load(policy_path, map_location="cpu", weights_only=False)
    auxiliary = torch.load(auxiliary_path, map_location="cpu", weights_only=False)
    changed = {
        name
        for name, value in policy["model_state_dict"].items()
        if not torch.equal(value, auxiliary["model_state_dict"][name])
    }
    assert changed
    assert changed <= {"distribution_head.weight", "distribution_head.bias"}
    assert (
        policy["auxiliary_target_normalization"]
        == auxiliary["auxiliary_target_normalization"]
    )
    assert policy["config"]["alpha_only"]
    model = load_mdn_checkpoint(policy_path)
    with pytest.raises(ValueError, match="protected"):
        MDNAuxiliaryTrainer(model)
    with pytest.raises(ValueError, match="Protected"):
        MDNTrainer(model)
    return policy


@pytest.mark.parametrize("estimator", ["unweighted", "ips", "dr"])
def test_logged_workflow_alpha_last_and_reproducible(
    tmp_path: Path, estimator: str
) -> None:
    data_dir = tmp_path / "logs"
    data_dir.mkdir()
    for index in range(20):
        record = _log_record()
        record["context"] = np.full(8, index / 20, dtype=np.float32)
        record["actual_payoff"] = np.asarray(1 + index / 20, dtype=np.float32)
        save_probability_aware_log(data_dir / f"{index:02}.npz", **record)
    baseline = tmp_path / "dr_baseline.pth"
    torch.manual_seed(0)
    model = MotiveDecompositionNetwork(input_dim=8, num_objectives=2, num_skills=32)
    torch.save({"model_state_dict": model.state_dict()}, baseline)
    states = []
    for run in range(2):
        random.seed(999 + run)  # Entry points must reset unrelated caller RNG state.
        np.random.seed(999 + run)
        torch.manual_seed(999 + run)
        policy = tmp_path / f"policy_{run}.pth"
        auxiliary = tmp_path / f"auxiliary_{run}.pth"
        result = train_mdn_from_probability_aware_logs(
            data_dir=data_dir,
            seed=42,
            device="cpu",
            skill_id_bucket_count=32,
            policy_checkpoint_path=str(policy),
            auxiliary_checkpoint_path=str(auxiliary),
            use_ips=estimator == "ips",
            use_doubly_robust=estimator == "dr",
            dr_baseline_checkpoint_path=str(baseline) if estimator == "dr" else None,
        )
        assert result["estimator"] == estimator
        states.append(assert_alpha_last(policy, auxiliary)["model_state_dict"])
    assert all(torch.equal(value, states[1][name]) for name, value in states[0].items())


def test_candidate_workflow_alpha_last_and_reproducible(tmp_path: Path) -> None:
    data_dir = tmp_path / "candidates"
    data_dir.mkdir()
    for index in range(20):
        _write_candidate_set(data_dir / f"{index:02}.npz", index / 20)
    states = []
    for run in range(2):
        random.seed(run + 123)
        policy = tmp_path / f"policy_{run}.pth"
        auxiliary = tmp_path / f"auxiliary_{run}.pth"
        train_mdn_from_candidate_set_directory(
            data_dir=data_dir,
            seed=42,
            device="cpu",
            skill_id_bucket_count=32,
            baseline_stats={"baseline_payoff": 0.0, "baseline_motives": (0.0, 0.0)},
            policy_checkpoint_path=str(policy),
            auxiliary_checkpoint_path=str(auxiliary),
        )
        states.append(assert_alpha_last(policy, auxiliary)["model_state_dict"])
    assert all(torch.equal(value, states[1][name]) for name, value in states[0].items())


def test_policy_shuffle_is_independent_of_global_python_randomness() -> None:
    records = [
        replace(_decision_record(), context=(index / 20,) * 8) for index in range(20)
    ]
    states = []
    for caller_seed in (7, 99):
        torch.manual_seed(42)
        model = MotiveDecompositionNetwork(
            input_dim=8, num_objectives=2, hidden_dim=8, num_skills=4
        )
        trainer = MDNTrainer(
            model, MDNTrainerConfig(random_seed=42, alpha_only=True), device="cpu"
        )
        random.seed(caller_seed)
        trainer.train_records(records)
        states.append(
            {name: value.clone() for name, value in model.state_dict().items()}
        )
    assert all(torch.equal(value, states[1][name]) for name, value in states[0].items())


def test_shuffle_state_survives_checkpoint(tmp_path: Path) -> None:
    model = MotiveDecompositionNetwork(
        input_dim=8, num_objectives=2, hidden_dim=8, num_skills=4
    )
    trainer = MDNTrainer(
        model, MDNTrainerConfig(random_seed=42, alpha_only=True), device="cpu"
    )
    trainer._shuffle_rng.shuffle(list(range(20)))
    path = tmp_path / "policy.pth"
    trainer.save_checkpoint(path)
    restored = MDNTrainer.from_checkpoint(path, load_mdn_checkpoint(path), device="cpu")
    assert restored._shuffle_rng.getstate() == trainer._shuffle_rng.getstate()


def test_alpha_phase_clears_stale_auxiliary_gradients() -> None:
    model = MotiveDecompositionNetwork(
        input_dim=8, num_objectives=2, hidden_dim=8, num_skills=4
    )
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 1000.0)
    trainer = MDNTrainer(model, MDNTrainerConfig(alpha_only=True), device="cpu")
    assert all(parameter.grad is None for parameter in model.parameters())
    trainer.train_records([_decision_record()])
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if not name.startswith("distribution_head.")
    )
