"""Train alpha last from candidate outcomes, with all other MDN parameters frozen.

Current-policy Dirichlet samples receive a fixed, externally specified utility.
Exact certification and regional applicability govern selection. This is an
optional outcome-based objective, not a predictor of user/MetaMo preferences.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from generator.mdn import MotiveDecompositionNetwork
from generator.train_mdn_margin_support import grouped_split
from utils.mdn_checkpoint_loader import load_mdn_checkpoint
from utils.support_geometry import worst_case_over_support_region

# Numerical and experiment defaults; these preserve the initial trainer behaviour.
REGION_MEMBERSHIP_TOLERANCE = 1e-9
VALIDATION_IMPROVEMENT_TOLERANCE = 1e-8
FOCUSED_PRIORITY_WEIGHT = 0.8
GRADIENT_CLIP_NORM = 1.0
DEFAULT_CERTIFICATION_EPSILON = 0.2
LOG_EVERY_EPOCHS = 10


def freeze_except_alpha(model: MotiveDecompositionNetwork) -> None:
    model.eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("distribution_head."))
        parameter.grad = None


def load_data(
    directory: str | Path,
    baseline: str,
    scales_file: str | Path | None = None,
    payoff_scale: float = 1.0,
) -> dict[str, Any]:
    """Load raw candidate sets; scale once, retain repeat observations and provenance."""
    if not np.isfinite(payoff_scale) or payoff_scale <= 0:
        raise ValueError("payoff_scale must be finite and positive")
    supplied_scales = (
        None
        if scales_file is None
        else np.asarray(
            json.loads(Path(scales_file).read_text())["divisors"], dtype=float
        )
    )
    records, sources, reference = [], [], None
    for path in sorted(Path(directory).glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            context = np.asarray(data["context"], dtype=np.float32)
            candidate_names = data["candidate_skill_ids"].astype(str)
            candidate_motives = np.asarray(data["candidate_motives"], dtype=float)
            payoffs = np.asarray(data["candidate_payoffs"], dtype=float)
            if (
                context.ndim != 1
                or not len(context)
                or candidate_names.ndim != 1
                or len(candidate_names) < 2
                or len(set(candidate_names)) != len(candidate_names)
            ):
                raise ValueError("Require flat contexts and distinct candidate IDs")
            if (
                candidate_motives.ndim != 2
                or candidate_motives.shape[0] != len(candidate_names)
                or candidate_motives.shape[1] < 2
                or payoffs.shape != (len(candidate_names),)
            ):
                raise ValueError("Invalid candidate outcome dimensions")
            if (
                not all(
                    np.isfinite(array).all()
                    for array in (context, candidate_motives, payoffs)
                )
                or (candidate_names == baseline).sum() != 1
            ):
                raise ValueError(
                    "Require finite data and exactly one baseline candidate"
                )
            if "values_are_raw" in data and not bool(data["values_are_raw"]):
                raise ValueError(
                    "Only raw outcomes are supported; refusing double scaling"
                )
            embedded_scales = (
                np.asarray(data["objective_scales"], dtype=float)
                if "objective_scales" in data
                else None
            )
            scales = supplied_scales if supplied_scales is not None else embedded_scales
            if scales is None:
                scales = np.ones(candidate_motives.shape[1])
            if (
                scales.shape != (candidate_motives.shape[1],)
                or not np.isfinite(scales).all()
                or (scales <= 0).any()
            ):
                raise ValueError("Invalid motive divisors")
            if (
                supplied_scales is not None
                and embedded_scales is not None
                and (
                    embedded_scales.shape != scales.shape
                    or not np.allclose(embedded_scales, scales)
                )
            ):
                raise ValueError("Supplied and embedded scales disagree")
            objective_names = (
                tuple(map(str, data["objective_names"]))
                if "objective_names" in data
                else tuple(
                    f"objective_{objective_index}"
                    for objective_index in range(candidate_motives.shape[1])
                )
            )
            if len(objective_names) != candidate_motives.shape[1] or len(
                set(objective_names)
            ) != len(objective_names):
                raise ValueError("Invalid objective names")
            gamma = float(data["gamma"]) if "gamma" in data else None
            if gamma is not None and (not np.isfinite(gamma) or not 0 <= gamma <= 1):
                raise ValueError("Invalid discount")
            contract = (
                len(context),
                tuple(sorted(candidate_names)),
                objective_names,
                tuple(scales),
                str(data["env_id"]) if "env_id" in data else None,
                gamma,
            )
            if reference is not None and contract != reference:
                raise ValueError(
                    "Mixed dimensions, candidate pools, objective order, scales, environments or discounts"
                )
            reference = contract
            baseline_index = int(np.flatnonzero(candidate_names == baseline)[0])
            # Stable lexical tie-breaking; baseline is fallback only.
            indices = sorted(
                (
                    candidate_index
                    for candidate_index in range(len(candidate_names))
                    if candidate_index != baseline_index
                ),
                key=lambda candidate_index: candidate_names[candidate_index],
            ) + [baseline_index]
            records.append(
                (
                    context,
                    (candidate_motives[indices] - candidate_motives[baseline_index])
                    / scales,
                    (payoffs[indices] - payoffs[baseline_index]) / payoff_scale,
                    candidate_motives[indices],
                    payoffs[indices],
                )
            )
            sources.append(
                {
                    "path": str(path.resolve()),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    if not records:
        raise ValueError("No candidate-set NPZ files found")
    arrays = [
        np.stack([record[field_index] for record in records])
        for field_index in range(5)
    ]
    return dict(
        zip(("x", "dn", "dr", "raw_motives", "raw_payoffs"), arrays),
        sources=sources,
        objective_names=list(reference[2]),
        scales=[float(divisor) for divisor in reference[3]],
        env_id=reference[4],
        gamma=reference[5],
        candidate_names=sorted(str(name) for name in reference[1] if name != baseline)
        + [baseline],
    )


def admission_masks(
    motive_deltas: np.ndarray,
    payoff_deltas: np.ndarray,
    support_caps: np.ndarray,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CDS then PDS union: PDS with nonnegative epsilon includes CDS."""
    full_admitted = payoff_deltas + motive_deltas.min(-1) >= -epsilon
    region_admitted = np.zeros_like(full_admitted)
    for context_index in range(len(motive_deltas)):
        for candidate_index in range(motive_deltas.shape[1] - 1):
            region_admitted[context_index, candidate_index] = (
                payoff_deltas[context_index, candidate_index]
                + worst_case_over_support_region(
                    motive_deltas[context_index, candidate_index],
                    support_caps[context_index],
                )
                >= -epsilon
            )
    full_admitted[:, -1] = False
    region_admitted[:, -1] = False
    return torch.as_tensor(full_admitted), torch.as_tensor(region_admitted)


def select(
    weights: torch.Tensor,
    motive_deltas: torch.Tensor,
    payoff_deltas: torch.Tensor,
    full_admitted: torch.Tensor,
    region_admitted: torch.Tensor,
    support_caps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """weights (S,B,M); return selected indices and whether no skill applies."""
    covered = (weights <= support_caps[None, :, :] + REGION_MEMBERSHIP_TOLERANCE).all(
        -1
    )
    eligible = full_admitted[None, :, :] | (
        region_admitted[None, :, :] & covered[:, :, None]
    )
    fallback = ~eligible.any(-1)
    eligible = eligible.clone()
    eligible[:, :, -1] = fallback
    scores = payoff_deltas[None, :, :] + torch.einsum(
        "sbm,bkm->sbk", weights, motive_deltas
    )
    return scores.masked_fill(~eligible, -torch.inf).argmax(-1), fallback


def reinforce_loss(
    alpha: torch.Tensor,
    utility: torch.Tensor,
    motive_deltas: torch.Tensor,
    payoff_deltas: torch.Tensor,
    full_admitted: torch.Tensor,
    region_admitted: torch.Tensor,
    support_caps: torch.Tensor,
    samples: int,
) -> torch.Tensor:
    distribution = torch.distributions.Dirichlet(alpha)
    # Detached current-policy samples: score-function gradient, not pathwise log_prob.
    weights = distribution.sample((samples,))
    chosen, _ = select(
        weights,
        motive_deltas,
        payoff_deltas,
        full_admitted,
        region_admitted,
        support_caps,
    )
    reward = (
        utility[None, :, :]
        .expand(samples, -1, -1)
        .gather(-1, chosen[:, :, None])
        .squeeze(-1)
    )
    mean_choice, _ = select(
        (alpha / alpha.sum(-1, keepdim=True)).detach()[None, :, :],
        motive_deltas,
        payoff_deltas,
        full_admitted,
        region_admitted,
        support_caps,
    )
    baseline = utility.gather(-1, mean_choice[0, :, None]).squeeze(-1)
    advantage = (reward - baseline[None, :]).detach()
    return -(distribution.log_prob(weights) * advantage).mean()


def evaluate(
    model: MotiveDecompositionNetwork,
    contexts: torch.Tensor,
    motive_deltas: torch.Tensor,
    payoff_deltas: torch.Tensor,
    full_admitted: torch.Tensor,
    region_admitted: torch.Tensor,
    support_caps: torch.Tensor,
    utility: torch.Tensor,
    raw_motives: torch.Tensor,
    raw_payoffs: torch.Tensor,
    utility_weights: Sequence[float] | np.ndarray,
) -> dict[str, dict[str, Any]]:
    with torch.no_grad():
        alpha, _ = model(contexts)
        proposed = alpha / alpha.sum(-1, keepdim=True)
        profiles = {
            "alpha_mean": proposed,
            "balanced": torch.full_like(proposed, 1 / proposed.shape[1]),
            "fixed_evaluation": torch.as_tensor(
                utility_weights, dtype=proposed.dtype
            ).expand_as(proposed),
        }
        for objective_index in range(proposed.shape[1]):
            weights = torch.full_like(
                proposed, (1.0 - FOCUSED_PRIORITY_WEIGHT) / (proposed.shape[1] - 1)
            )
            weights[:, objective_index] = FOCUSED_PRIORITY_WEIGHT
            profiles[f"focused_{objective_index}"] = weights
        result = {}
        for name, weights in profiles.items():
            indices, fallback = select(
                weights[None, :, :],
                motive_deltas,
                payoff_deltas,
                full_admitted,
                region_admitted,
                support_caps,
            )
            indices = indices[0]
            row_indices = torch.arange(len(indices))
            result[name] = {
                "utility": float(utility[row_indices, indices].mean()),
                "fallback_rate": float(fallback.float().mean()),
                "regional_selection_rate": float(
                    (
                        region_admitted[row_indices, indices]
                        & ~full_admitted[row_indices, indices]
                        & ~fallback[0]
                    )
                    .float()
                    .mean()
                ),
                "mean_raw_motives": raw_motives[row_indices, indices].mean(0).tolist(),
                "mean_raw_payoff": float(raw_payoffs[row_indices, indices].mean()),
                "selected_region_excludes_evaluation_weights_rate": float(
                    (
                        region_admitted[row_indices, indices]
                        & ~full_admitted[row_indices, indices]
                        & ~fallback[0]
                        & ~(
                            torch.as_tensor(utility_weights, dtype=support_caps.dtype)
                            <= support_caps + REGION_MEMBERSHIP_TOLERANCE
                        ).all(-1)
                    )
                    .float()
                    .mean()
                ),
                "inside_support_rate": float(
                    (weights <= support_caps + REGION_MEMBERSHIP_TOLERANCE)
                    .all(-1)
                    .float()
                    .mean()
                ),
                "selections": indices.tolist(),
            }
        result["alpha_mean"]["mean_weights"] = proposed.mean(0).tolist()
        result["alpha_mean"]["weight_std"] = proposed.std(0, unbiased=False).tolist()
        result["alpha_mean"]["different_from_fixed_evaluation"] = sum(
            alpha_choice != fixed_choice
            for alpha_choice, fixed_choice in zip(
                result["alpha_mean"]["selections"],
                result["fixed_evaluation"]["selections"],
            )
        )
        return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--baseline-candidate-id", required=True)
    parser.add_argument("--scales-file")
    parser.add_argument("--payoff-scale", type=float, default=1.0)
    parser.add_argument(
        "--utility-weights",
        type=float,
        nargs="+",
        required=True,
        help="Fixed evaluation preference, never generated by alpha",
    )
    parser.add_argument("--utility-payoff-weight", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=DEFAULT_CERTIFICATION_EPSILON)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Evaluate all supplied contexts without updates or splitting",
    )
    args = parser.parse_args(argv)
    numeric_settings = [
        args.payoff_scale,
        args.epsilon,
        args.learning_rate,
        args.utility_payoff_weight,
        *args.utility_weights,
    ]
    if (
        not np.isfinite(numeric_settings).all()
        or min(args.epsilon, args.utility_payoff_weight) < 0
        or min(args.payoff_scale, args.learning_rate) <= 0
        or min(args.epochs, args.patience, args.samples, args.batch_size) < 1
        or args.seed < 0
    ):
        parser.error("Invalid numerical settings")
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        raise FileExistsError("Use a new output directory")
    data = load_data(
        args.data_dir, args.baseline_candidate_id, args.scales_file, args.payoff_scale
    )
    evaluation_weights = np.asarray(args.utility_weights)
    if (
        evaluation_weights.shape != (data["dn"].shape[-1],)
        or (evaluation_weights < 0).any()
        or not np.isclose(evaluation_weights.sum(), 1.0)
    ):
        parser.error(
            "Utility weights must be nonnegative, sum to one, and match objectives"
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = load_mdn_checkpoint(args.base_checkpoint, map_location="cpu")
    if model.input_dim != data["x"].shape[1] or model.num_objectives != len(
        evaluation_weights
    ):
        raise ValueError("Checkpoint/data dimensions mismatch")
    freeze_except_alpha(model)
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    contexts, motive_deltas, payoff_deltas, raw_motives, raw_payoffs = [
        torch.tensor(data[key], dtype=torch.float32)
        for key in ("x", "dn", "dr", "raw_motives", "raw_payoffs")
    ]
    with torch.no_grad():
        support_caps = model(contexts)[1]
    full_admitted, region_admitted = admission_masks(
        data["dn"], data["dr"], support_caps.numpy(), args.epsilon
    )
    utility = args.utility_payoff_weight * payoff_deltas + (
        motive_deltas * torch.as_tensor(evaluation_weights, dtype=motive_deltas.dtype)
    ).sum(-1)
    splits = (
        {"evaluation": np.arange(len(contexts))}
        if args.evaluate_only
        else grouped_split(data["x"], args.seed)
    )

    def metrics(indices: np.ndarray) -> dict[str, dict[str, Any]]:
        return evaluate(
            model,
            contexts[indices],
            motive_deltas[indices],
            payoff_deltas[indices],
            full_admitted[indices],
            region_admitted[indices],
            support_caps[indices],
            utility[indices],
            raw_motives[indices],
            raw_payoffs[indices],
            evaluation_weights,
        )

    initial = {
        key: metrics(indices) for key, indices in splits.items() if key != "train"
    }
    best_epoch = 0
    history = []
    max_gradient_norm = 0.0
    if not args.evaluate_only:
        optimizer = torch.optim.Adam(
            model.distribution_head.parameters(), lr=args.learning_rate
        )
        best_utility = initial["validation"]["alpha_mean"]["utility"]
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
        random_generator = np.random.default_rng(args.seed)
        for epoch in range(1, args.epochs + 1):
            losses = []
            order = random_generator.permutation(splits["train"])
            for start in range(0, len(order), args.batch_size):
                indices = order[start : start + args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                alpha, _ = model(contexts[indices])
                loss = reinforce_loss(
                    alpha,
                    utility[indices],
                    motive_deltas[indices],
                    payoff_deltas[indices],
                    full_admitted[indices],
                    region_admitted[indices],
                    support_caps[indices],
                    args.samples,
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite alpha loss")
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.distribution_head.parameters(),
                    GRADIENT_CLIP_NORM,
                    error_if_nonfinite=True,
                )
                max_gradient_norm = max(max_gradient_norm, float(gradient_norm))
                optimizer.step()
                losses.append(float(loss.detach()))
            validation_utility = metrics(splits["validation"])["alpha_mean"]["utility"]
            if validation_utility > best_utility + VALIDATION_IMPROVEMENT_TOLERANCE:
                best_utility = validation_utility
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            epoch_metrics = {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "validation_mean_selection_utility": validation_utility,
            }
            history.append(epoch_metrics)
            if epoch == 1 or epoch % LOG_EVERY_EPOCHS == 0:
                print(epoch_metrics, flush=True)
            if epochs_without_improvement >= args.patience:
                break
        model.load_state_dict(best_state)
    changed = [
        key
        for key, value in model.state_dict().items()
        if not torch.equal(value, before[key])
    ]
    if any(not key.startswith("distribution_head.") for key in changed):
        raise RuntimeError("A frozen component changed")
    report = {
        "settings": vars(args),
        "objective_names": data["objective_names"],
        "scales": data["scales"],
        "env_id": data["env_id"],
        "gamma": data["gamma"],
        "candidate_names": data["candidate_names"],
        "sources": data["sources"],
        "base_sha256": hashlib.sha256(
            Path(args.base_checkpoint).read_bytes()
        ).hexdigest(),
        "scales_sha256": hashlib.sha256(Path(args.scales_file).read_bytes()).hexdigest()
        if args.scales_file
        else None,
        "splits": {key: value.tolist() for key, value in splits.items()},
        "initial": initial,
        "final": {
            key: metrics(indices) for key, indices in splits.items() if key != "train"
        },
        "history": history,
        "best_epoch": best_epoch,
        "max_alpha_gradient_norm": max_gradient_norm,
        "changed_parameters": changed,
        "frozen_parameters_unchanged": True,
        "method": "On-policy sampled Dirichlet score-function gradient; frozen representation/support/auxiliary; fixed utility; checkpoint chosen by deterministic mean-priority selection utility.",
        "scope": "Offline development replay. Base checkpoint may have seen these contexts. Same outcomes used for evidence and utility; not fresh simulator performance. With payoff coefficient 1, fixed evaluation weights maximize utility within their own eligible pool; alpha may change regional eligibility. Certification applies at selection weights, not necessarily evaluation weights. Mean-weight evaluation does not establish sampled deployment performance.",
    }
    output_dir.mkdir(parents=True)
    if not args.evaluate_only:
        base = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
        saved = {
            key: copy.deepcopy(base[key])
            for key in (
                "auxiliary_target_normalization",
                "auxiliary_q_calibration",
                "support_training",
                "model_config",
            )
            if isinstance(base, dict) and key in base
        }
        saved.update(
            model_state_dict=model.state_dict(),
            alpha_training=report,
            training_protection={"freeze_trunk": True, "alpha_trained_last": True},
        )
        torch.save(saved, output_dir / "alpha.pth")
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print("Summary:", output_dir / "summary.json")
    if not args.evaluate_only:
        print("Checkpoint:", output_dir / "alpha.pth")
    for part, values in report["final"].items():
        print(part, {key: round(value["utility"], 6) for key, value in values.items()})


if __name__ == "__main__":
    main()
