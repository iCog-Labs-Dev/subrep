import json
from pathlib import Path

import numpy as np
import pytest
import torch

from certification.pds_test import PDSGate
from generator.mdn import MotiveDecompositionNetwork
from generator.train_mdn_alpha import (
    admission_masks,
    freeze_except_alpha,
    load_data,
    main,
    reinforce_loss,
    select,
)
from generator.train_mdn_margin_support import grouped_split, margin_loss
from utils.mdn_checkpoint_loader import load_mdn_checkpoint


def fixture_data(
    tmp_path: Path, objective_count: int = 2
) -> tuple[Path, Path, MotiveDecompositionNetwork]:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for context_index in range(16):
        motives = np.zeros((3, objective_count))
        motives[1, 0] = 1.0
        motives[2, 1] = 1.0
        np.savez(
            data_dir / f"{context_index:02}.npz",
            context=np.array([context_index / 16, 1.0, 0.0], np.float32),
            candidate_skill_ids=["idle", "a", "b"],
            candidate_payoffs=[0.0, 0.0, 0.0],
            candidate_motives=motives,
            values_are_raw=True,
            objective_scales=np.ones(objective_count),
        )
    torch.manual_seed(10)
    model = MotiveDecompositionNetwork(
        input_dim=3, num_objectives=objective_count, hidden_dim=8, num_skills=4
    )
    base_checkpoint = tmp_path / "base.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "auxiliary_target_normalization": {
                "mean": [1.0] * objective_count,
                "std": [2.0] * objective_count,
            },
            "auxiliary_q_calibration": {"slope": [1.0] * objective_count},
            "support_training": {"original": True},
        },
        base_checkpoint,
    )
    return data_dir, base_checkpoint, model


@pytest.mark.parametrize("objective_count", [2, 3, 4])
def test_exact_gates_and_fallback(objective_count: int) -> None:
    random_generator = np.random.default_rng(5)
    motive_deltas = random_generator.normal(size=(4, 5, objective_count))
    payoff_deltas = random_generator.normal(size=(4, 5))
    support_caps = np.full((4, objective_count), 0.8)
    full_admitted, region_admitted = admission_masks(
        motive_deltas, payoff_deltas, support_caps, 0.2
    )
    for context_index in range(4):
        for candidate_index in range(4):
            assert bool(full_admitted[context_index, candidate_index]) == PDSGate(
                0.2
            ).admit(
                payoff_deltas[context_index, candidate_index],
                motive_deltas[context_index, candidate_index],
            )
            assert bool(region_admitted[context_index, candidate_index]) == PDSGate(
                0.2
            ).admit(
                payoff_deltas[context_index, candidate_index],
                motive_deltas[context_index, candidate_index],
                support_values=support_caps[context_index],
            )
    full_admitted[:] = False
    region_admitted[:] = False
    chosen, fallback = select(
        torch.full((2, 4, objective_count), 1 / objective_count),
        torch.tensor(motive_deltas, dtype=torch.float32),
        torch.tensor(payoff_deltas, dtype=torch.float32),
        full_admitted,
        region_admitted,
        torch.tensor(support_caps),
    )
    assert (chosen == 4).all() and fallback.all()


def test_current_policy_gradient_updates_alpha_only_and_support_preserves_it() -> None:
    torch.manual_seed(3)
    model = MotiveDecompositionNetwork(
        input_dim=3, num_objectives=2, hidden_dim=8, num_skills=4
    )
    freeze_except_alpha(model)
    contexts = torch.ones(12, 3)
    motive_deltas = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]] * 12)
    payoff_deltas = torch.zeros(12, 3)
    full_admitted = torch.tensor([[True, True, False]] * 12)
    support_caps = torch.ones(12, 2)
    initial = {name: value.clone() for name, value in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.distribution_head.parameters(), lr=0.03)
    with torch.no_grad():
        before = model(contexts)[0]
        before_mean = (before[:, 0] / before.sum(-1)).mean()
    for _ in range(15):
        optimizer.zero_grad()
        alpha, _ = model(contexts)
        loss = reinforce_loss(
            alpha,
            motive_deltas[:, :, 0],
            motive_deltas,
            payoff_deltas,
            full_admitted,
            full_admitted,
            support_caps,
            128,
        )
        loss.backward()
        assert model.distribution_head.weight.grad.abs().sum() > 0
        optimizer.step()
    with torch.no_grad():
        after = model(contexts)[0]
        after_mean = (after[:, 0] / after.sum(-1)).mean()
    assert after_mean > before_mean
    for name, value in model.state_dict().items():
        if not name.startswith("distribution_head."):
            assert torch.equal(value, initial[name])
    # A real support optimization step must not perturb trained alpha.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("support_head."))
        parameter.grad = None
    support_opt = torch.optim.Adam(model.support_head.parameters(), lr=0.01)
    support_opt.zero_grad()
    loss, _ = margin_loss(model(contexts)[1], motive_deltas, payoff_deltas, 0.2, 0.1)
    loss.backward()
    support_opt.step()
    assert torch.equal(model(contexts)[0], after)


@pytest.mark.parametrize("objective_count", [2, 3, 4])
def test_cli_roundtrip_and_evaluate(tmp_path: Path, objective_count: int) -> None:
    data_dir, base_checkpoint, original = fixture_data(tmp_path, objective_count)
    output = tmp_path / "train"
    args = [
        "--data-dir",
        str(data_dir),
        "--base-checkpoint",
        str(base_checkpoint),
        "--output-dir",
        str(output),
        "--baseline-candidate-id",
        "idle",
        "--utility-weights",
        *map(str, [1.0] + [0.0] * (objective_count - 1)),
        "--epochs",
        "3",
        "--samples",
        "16",
        "--batch-size",
        "8",
    ]
    main(args)
    report = json.loads((output / "summary.json").read_text())
    assert report["frozen_parameters_unchanged"]
    assert report["max_alpha_gradient_norm"] > 0
    assert (
        report["final"]["test"]["alpha_mean"]["utility"]
        <= report["final"]["test"]["fixed_evaluation"]["utility"] + 1e-6
    )
    loaded = load_mdn_checkpoint(output / "alpha.pth")
    for name, value in original.state_dict().items():
        if not name.startswith("distribution_head."):
            assert torch.equal(value, loaded.state_dict()[name])
    payload = torch.load(output / "alpha.pth", weights_only=False)
    assert payload["support_training"] == {"original": True}
    assert payload["auxiliary_target_normalization"]["std"] == [2.0] * objective_count
    from generator.mdn_auxiliary_trainer import MDNAuxiliaryTrainer
    from generator.mdn_trainer import MDNTrainer

    with pytest.raises(ValueError, match="protected"):
        MDNAuxiliaryTrainer(loaded)
    with pytest.raises(ValueError, match="Protected"):
        MDNTrainer(loaded)
    evaluation_args = args.copy()
    evaluation_args[evaluation_args.index("--output-dir") + 1] = str(tmp_path / "eval")
    evaluation_args[evaluation_args.index("--base-checkpoint") + 1] = str(
        output / "alpha.pth"
    )
    main(evaluation_args + ["--evaluate-only"])
    evaluation_report = json.loads((tmp_path / "eval/summary.json").read_text())
    assert (
        evaluation_report["changed_parameters"] == []
        and len(evaluation_report["splits"]["evaluation"]) == 16
    )
    with pytest.raises(FileExistsError):
        main(args)


def test_scaling_and_group_splits(tmp_path: Path) -> None:
    data_dir, _, _ = fixture_data(tmp_path)
    dataset = load_data(data_dir, "idle")
    assert dataset["candidate_names"] == ["a", "b", "idle"]
    contexts = np.repeat(dataset["x"], 2, axis=0)
    splits = grouped_split(contexts, 42)
    sets = [
        {tuple(contexts[context_index]) for context_index in ids}
        for ids in splits.values()
    ]
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
    scale = tmp_path / "scale.json"
    scale.write_text(json.dumps({"divisors": [2, 1]}))
    with pytest.raises(ValueError, match="disagree"):
        load_data(data_dir, "idle", scale)
    with pytest.raises(ValueError, match="baseline"):
        load_data(data_dir, "missing")
    with pytest.raises(ValueError):
        load_data(data_dir, "idle", payoff_scale=float("nan"))


def test_support_cli_preserves_alpha_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from generator.train_mdn_margin_support import main as support_main

    data_dir, base_checkpoint, model = fixture_data(tmp_path)
    payload = torch.load(base_checkpoint, weights_only=False)
    payload.update(
        alpha_training={"test": True}, training_protection={"freeze_trunk": True}
    )
    torch.save(payload, base_checkpoint)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--data-dir",
            str(data_dir),
            "--base-checkpoint",
            str(base_checkpoint),
            "--output-dir",
            str(tmp_path / "support"),
            "--baseline-candidate-id",
            "idle",
            "--epochs",
            "2",
        ],
    )
    support_main()
    loaded = torch.load(tmp_path / "support/support.pth", weights_only=False)
    assert loaded["alpha_training"] == {"test": True}
    assert loaded["training_protection"]["freeze_trunk"]
    contexts = torch.ones(3)
    assert torch.equal(
        model(contexts)[0],
        load_mdn_checkpoint(tmp_path / "support/support.pth")(contexts)[0],
    )


def test_regional_selection_does_not_imply_evaluation_priority_coverage() -> None:
    from generator.train_mdn_alpha import evaluate

    model = MotiveDecompositionNetwork(
        input_dim=3, num_objectives=2, hidden_dim=8, num_skills=4
    )
    with torch.no_grad():
        model.distribution_head.weight.zero_()
        model.distribution_head.bias.copy_(torch.tensor([-1.0, 2.0]))
    contexts = torch.ones(1, 3)
    motive_deltas = torch.tensor([[[-1.0, 1.0], [0.0, 0.0]]])
    payoff_deltas = torch.zeros(1, 2)
    full_admitted = torch.tensor([[False, False]])
    region_admitted = torch.tensor([[True, False]])
    support_caps = torch.tensor([[0.2, 0.9]])
    result = evaluate(
        model,
        contexts,
        motive_deltas,
        payoff_deltas,
        full_admitted,
        region_admitted,
        support_caps,
        torch.tensor([[1.0, 0.0]]),
        motive_deltas,
        payoff_deltas,
        [0.5, 0.5],
    )
    assert result["alpha_mean"]["regional_selection_rate"] == 1
    assert result["alpha_mean"]["selected_region_excludes_evaluation_weights_rate"] == 1
    assert result["fixed_evaluation"]["fallback_rate"] == 1
