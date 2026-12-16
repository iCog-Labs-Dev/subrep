"""Train the MetaMo-conditioned MDN and choose its settings by the written rule.

    python -m experiments.lunar_lander_mdn.train --settings experiments/lunar_lander_mdn/development_settings.json
        [--output models/lunar_metamo_mdn.pth]

Reads the collected rows (`collect.py`). For every (lambda, kappa) in the
settings:

1. targets per row (`targets.py`): the Dirichlet mean from MetaMo's weight and
   the outcome weight set, alpha* = kappa * mean, and the support target;
2. the network is fitted on the training rows (log-MSE on alpha, MSE on the
   support where a row has one), with early stopping on the validation rows;
3. the mdn arm runs over the validation sequences, held-out.

Then the settings' selection rule picks one pair: drop the pairs that fail the
coverage thresholds, keep the highest held-out landed rate, then the lower
mean fuel use, then the smaller kappa. The chosen network is written as a
version "2.0" checkpoint with its settings, metrics, the whole validation
table, the data fingerprint and the MetaMo commit. Only development starts are
read. Exits 3, writing nothing, when no pair passes the coverage thresholds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import demo.run_lunar_lander_metamo as lunar_demo  # noqa: E402
from bridge.mdn_priorities import ContextualMdnPriorities, fit_normalisation  # noqa: E402
from experiments.lunar_lander_adaptive.provenance import git_state  # noqa: E402
from experiments.lunar_lander_mdn import loop  # noqa: E402
from experiments.lunar_lander_mdn.targets import (  # noqa: E402
    decision_targets,
    options_from_row,
    simplex_lattice,
)

OBJECTIVES = ("Safety", "Fuel")
FUEL = 1


def load_rows(settings: Dict[str, Any], split: str) -> Dict[str, Any]:
    path = REPO / settings["data_dir"] / f"rows_{split}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data


def targets_for(rows: Sequence[Dict[str, Any]], lam: float, kappa: float, lattice: np.ndarray) -> Dict[str, np.ndarray]:
    alpha, support, has_support = [], [], []
    for row in rows:
        t = decision_targets(row["metamo_weights"], options_from_row(row), lam=lam, kappa=kappa, lattice=lattice)
        alpha.append(t["alpha"])
        has_support.append(t["support"] is not None)
        support.append(t["support"] if t["support"] is not None else np.zeros(len(t["alpha"])))
    return {"alpha": np.asarray(alpha), "support": np.asarray(support), "has_support": np.asarray(has_support)}


def fit(
    train_x: np.ndarray, train_t: Dict[str, np.ndarray],
    valid_x: np.ndarray, valid_t: Dict[str, np.ndarray],
    *, settings: Dict[str, Any], feature_names: Sequence[str],
) -> Tuple[ContextualMdnPriorities, Dict[str, Any]]:
    """Fit one network with early stopping; returns the best-validation model and its curve's summary."""
    import torch

    from generator.mdn import MotiveDecompositionNetwork

    cfg = settings["training"]
    torch.manual_seed(int(cfg["seed"]))
    mean, scale = fit_normalisation(train_x)
    network = MotiveDecompositionNetwork(input_dim=train_x.shape[1], num_objectives=len(OBJECTIVES),
                                         hidden_dim=int(cfg["hidden_dim"]), num_skills=1)
    model = ContextualMdnPriorities(network, objectives=OBJECTIVES, feature_names=feature_names,
                                    mean=mean, scale=scale)
    tensors = {}
    for name, x, t in (("train", train_x, train_t), ("valid", valid_x, valid_t)):
        tensors[name] = (
            torch.as_tensor(x, dtype=torch.float32),
            torch.as_tensor(t["alpha"], dtype=torch.float32),
            torch.as_tensor(t["support"], dtype=torch.float32),
            torch.as_tensor(t["has_support"], dtype=torch.bool),
        )

    def loss(split: str) -> Tuple[Any, float, float]:
        x, alpha_t, support_t, mask = tensors[split]
        alpha, support = model.model.forward_inference(x)
        alpha_loss = torch.mean((torch.log(alpha) - torch.log(alpha_t)) ** 2)
        support_loss = (torch.mean((support[mask] - support_t[mask]) ** 2) if bool(mask.any())
                        else torch.zeros(()))
        return alpha_loss + support_loss, float(alpha_loss), float(support_loss)

    optimiser = torch.optim.Adam(network.parameters(), lr=float(cfg["learning_rate"]))
    best = (float("inf"), None, 0)
    waited = 0
    for epoch in range(int(cfg["max_epochs"])):
        network.train()
        optimiser.zero_grad()
        total, _, _ = loss("train")
        total.backward()
        optimiser.step()
        network.eval()
        with torch.no_grad():
            valid, _, _ = loss("valid")
        if float(valid) < best[0] - 1e-9:
            best = (float(valid), {k: v.clone() for k, v in network.state_dict().items()}, epoch)
            waited = 0
        else:
            waited += 1
            if waited >= int(cfg["patience"]):
                break
    network.load_state_dict(best[1])
    network.eval()
    with torch.no_grad():
        train_total, train_alpha, train_support = loss("train")
        valid_total, valid_alpha, valid_support = loss("valid")
    return model, {
        "stop_epoch": int(best[2]),
        "epochs_run": int(epoch + 1),
        "train_loss": float(train_total), "train_alpha_log_mse": train_alpha, "train_support_mse": train_support,
        "validation_loss": float(valid_total), "validation_alpha_log_mse": valid_alpha,
        "validation_support_mse": valid_support,
    }


def validate_arm(model: ContextualMdnPriorities, settings: Dict[str, Any], cache: Any) -> Dict[str, Any]:
    """The mdn arm over the validation sequences, held-out: landing, fuel, coverage, CVaR-only admissions."""
    steps: List[Dict[str, Any]] = []
    for seeds in loop.sequences(settings, "validation"):
        controller = loop.arm_controller("mdn", settings, model)
        steps += loop.run_sequence(controller, cache, seeds, settings=settings,
                                   flight_offset=int(settings["held_out_execution_offset"]))
    return arm_metrics(steps)


def arm_metrics(steps: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(steps)
    mdn_steps = [s for s in steps if s["mdn"] is not None]
    cvar_only = [c for s in steps for c in s["candidates"]
                 if c["admitted"] and (c["gate_verdicts"] or {}).get("pds") is False]
    selected_cvar_only = [s for s in steps if any(
        c["skill_id"] == s["selected"] and c["admitted"] and (c["gate_verdicts"] or {}).get("pds") is False
        for c in s["candidates"])]
    return {
        "decisions": n,
        "landed_rate": sum(s["result"] == "landed" for s in steps) / n,
        "mean_flown_fuel": float(np.mean([s["flown_delta_n"][FUEL] for s in steps])),
        "refusal_rate": (sum(s["mdn"]["refused"] for s in mdn_steps) / len(mdn_steps)) if mdn_steps else None,
        "metamo_inside_region_rate": (sum(s["mdn"]["metamo_inside_region"] for s in mdn_steps) / len(mdn_steps)
                                      if mdn_steps else None),
        "abstentions": sum(s["selected"] is None for s in steps),
        "cvar_only_admissions": len(cvar_only),
        "cvar_only_admissions_landed_on_unseen_start": sum(c["held_out_result"] == "landed" for c in cvar_only),
        "cvar_only_selections": len(selected_cvar_only),
        "cvar_only_selections_landed": sum(s["result"] == "landed" for s in selected_cvar_only),
    }


def passes_coverage(metrics: Dict[str, Any], coverage: Dict[str, float]) -> bool:
    return (metrics["metamo_inside_region_rate"] is not None
            and metrics["metamo_inside_region_rate"] >= coverage["metamo_inside_region_min"]
            and metrics["refusal_rate"] <= coverage["refusal_rate_max"])


def choose(table: Sequence[Dict[str, Any]], coverage: Dict[str, float]) -> Optional[Dict[str, Any]]:
    """The settings' selection rule: coverage, then landed rate, then fuel use, then the smaller kappa.

    Fuel deltas are negative when fuel is spent, so less fuel use is the larger value.
    """
    eligible = [row for row in table if passes_coverage(row["validation_arm"], coverage)]
    if not eligible:
        return None
    return min(eligible, key=lambda row: (-row["validation_arm"]["landed_rate"],
                                          -row["validation_arm"]["mean_flown_fuel"], row["kappa"]))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="defaults to the settings' checkpoint")
    parser.add_argument("--report", type=Path, default=REPO / "runs" / "lunar_lander_mdn" / "training_report.json")
    args = parser.parse_args(argv)
    settings = loop.load_settings(args.settings)
    output = args.output or REPO / settings["checkpoint"]

    train, valid = load_rows(settings, "training"), load_rows(settings, "validation")
    names = tuple(train["feature_names"])
    if tuple(valid["feature_names"]) != names or names != loop.feature_names(settings):
        raise SystemExit("the collected rows were made with other input features; collect again")
    train_x = np.asarray([r["psi"] for r in train["rows"]], dtype=np.float64)
    valid_x = np.asarray([r["psi"] for r in valid["rows"]], dtype=np.float64)
    lattice = simplex_lattice(len(OBJECTIVES), float(settings["training"]["lattice_step"]))
    cache, _ = loop.cache_for(settings, "validation")

    table: List[Dict[str, Any]] = []
    models: Dict[Tuple[float, float], ContextualMdnPriorities] = {}
    for lam in settings["training"]["lambdas"]:
        for kappa in settings["training"]["kappas"]:
            train_t = targets_for(train["rows"], lam, kappa, lattice)
            valid_t = targets_for(valid["rows"], lam, kappa, lattice)
            model, fit_info = fit(train_x, train_t, valid_x, valid_t, settings=settings, feature_names=names)
            arm = validate_arm(model, settings, cache)
            row = {"lambda": float(lam), "kappa": float(kappa), "fit": fit_info, "validation_arm": arm,
                   "passes_coverage": passes_coverage(arm, settings["coverage"]),
                   "rows_with_support_target": int(train_t["has_support"].sum())}
            table.append(row)
            models[(float(lam), float(kappa))] = model
            print(f"lambda {lam:<4} kappa {kappa:<5} stop {fit_info['stop_epoch']:>4}  "
                  f"valid loss {fit_info['validation_loss']:.4f}  landed {arm['landed_rate']:.2f}  "
                  f"fuel {arm['mean_flown_fuel']:.1f}  refused {arm['refusal_rate']:.2f}  "
                  f"metamo-in {arm['metamo_inside_region_rate']:.2f}  cvar-only {arm['cvar_only_admissions']}",
                  flush=True)

    chosen = choose(table, settings["coverage"])
    report = {
        "settings": str(args.settings), "settings_sha256": loop.settings_digest(args.settings),
        "selection_rule": settings["selection_rule"], "coverage": settings["coverage"],
        "data": {split: {"sha256": d["sha256"], "rows": len(d["rows"]), "report": d["report"]}
                 for split, d in (("training", train), ("validation", valid))},
        "table": table,
        "chosen": None if chosen is None else {"lambda": chosen["lambda"], "kappa": chosen["kappa"]},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    if chosen is None:
        print("no (lambda, kappa) passes the coverage thresholds: run the second collection round; "
              f"nothing written. Report: {args.report}")
        return 3

    model = models[(chosen["lambda"], chosen["kappa"])]
    model.metadata = {
        "lambda": chosen["lambda"], "kappa": chosen["kappa"],
        "fit": chosen["fit"], "validation_arm": chosen["validation_arm"],
        "validation_table": table,
        "selection_rule": settings["selection_rule"],
        "settings": str(args.settings), "settings_sha256": report["settings_sha256"],
        "training_settings": settings["training"],
        "data": report["data"],
        "metamo_commit": lunar_demo.metamo_commit(),
        "trained_under": git_state(),
    }
    model.save(output)
    print(f"chose lambda {chosen['lambda']}, kappa {chosen['kappa']} -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
