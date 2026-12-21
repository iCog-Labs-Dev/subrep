"""Compare mean and robust skill selection on MO-LunarLander.

Both modes always run on the same candidate policies, priority regions,
certification settings and evaluation seeds.

    python -m demo.compare_lunar_selection_modes --smoke --out-dir demo/artifacts/robust_selection/smoke
    python -m demo.compare_lunar_selection_modes --out-dir demo/artifacts/robust_selection

Protocol (all seed ranges are fixed from --seed and the episode counts before
anything runs, and are disjoint):
    baseline seeds    -> idle-policy statistics used for certification
    estimation seeds  -> raw per-policy outcome estimates (r_hat, n_hat)
    evaluation seeds  -> outcomes of the selected skill; never used for selection

Estimates are pooled per policy, so a decision depends on the priority region
and not on the start state. Outcome units are discounted returns (--gamma).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from baseline.idle_policy import IdlePolicy
from env.skill_executor import SkillExecutor
from utils.mdn_record_builder import build_candidate_skill_record_any_gate
from utils.mdn_selection import NoEligibleSkillError, PriorityRegion

MODES = ("mean", "robust")
OBJECTIVES = ("safety", "fuel")


@dataclass(frozen=True)
class ComparisonConfig:
    seed: int = 42
    baseline_episodes: int = 10
    estimate_episodes: int = 10
    eval_episodes: int = 20
    regions: tuple[tuple[float, float], ...] = ((0.0, 1.0), (0.2, 0.8), (0.6, 0.8))
    gamma: float = 0.99
    max_steps: int | None = None
    epsilon: float | None = None  # None keeps the PDS gate's own default

    def __post_init__(self) -> None:
        for name in ("baseline_episodes", "estimate_episodes", "eval_episodes"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not self.regions:
            raise ValueError("at least one region is required")

    def seed_ranges(self) -> dict[str, tuple[int, int]]:
        """Inclusive [first, last] seed per role; disjoint by construction."""
        start = self.seed
        ranges = {}
        for role, count in (
            ("baseline", self.baseline_episodes),
            ("estimation", self.estimate_episodes),
            ("evaluation", self.eval_episodes),
        ):
            ranges[role] = (start, start + count - 1)
            start += count
        return ranges

    def seeds(self, role: str) -> list[int]:
        first, last = self.seed_ranges()[role]
        return list(range(first, last + 1))


class _EpisodeRecorder:
    """Env proxy that records landing, crash and fuel flags SkillExecutor discards."""

    def __init__(self, env: Any) -> None:
        self._env = env
        self.landed = self.crashed = False
        self.fuel_use = 0.0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def reset(self, *args: Any, **kwargs: Any):
        self.landed = self.crashed = False
        self.fuel_use = 0.0
        return self._env.reset(*args, **kwargs)

    def step(self, action: Any):
        result = self._env.step(action)
        info = result[4]
        self.landed = self.landed or bool(info.get("landing_success", False))
        self.crashed = self.crashed or bool(info.get("crashed", False))
        self.fuel_use -= float(info.get("fuel_usage", 0.0))  # engine costs are <= 0
        return result


def _seed_everything(seed: int, env: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    action_space = getattr(getattr(env, "env", None), "action_space", None)
    if action_space is not None:
        action_space.seed(seed)


def initial_observation(env: Any, seed: int) -> np.ndarray:
    obs, _ = env.reset(seed=seed)
    return np.asarray(obs, dtype=np.float32)


def rollout(
    env: Any,
    policy_fn: Callable,
    seed: int,
    *,
    gamma: float,
    max_steps: int | None,
) -> dict[str, Any]:
    """Run one episode from a seeded reset and return payoff, motives and event flags."""
    recorder = _EpisodeRecorder(env)
    _seed_everything(seed, env)
    reset = getattr(policy_fn, "reset", None)
    if callable(reset):
        reset(seed=seed)
    obs, _ = recorder.reset(seed=seed)
    executor = SkillExecutor(recorder, policy_fn, gamma=gamma, max_steps=max_steps)
    with contextlib.redirect_stdout(io.StringIO()):  # the executor prints a summary per episode
        payoff, motives, _ = executor.run_episode(initial_obs=obs)
    return {
        "payoff": float(payoff),
        "motives": np.asarray(motives, dtype=np.float64),
        "landed": recorder.landed,
        "crashed": recorder.crashed,
        "fuel_use": recorder.fuel_use,
    }


def estimate_candidates(env: Any, policies: Iterable[Any], config: ComparisonConfig) -> dict[str, dict]:
    """Raw per-policy estimates over the estimation seeds (no baseline subtracted)."""
    estimates: dict[str, dict] = {}
    for policy in policies:
        runs = [
            rollout(env, policy.policy_fn, seed, gamma=config.gamma, max_steps=config.max_steps)
            for seed in config.seeds("estimation")
        ]
        payoffs = np.array([r["payoff"] for r in runs])
        motives = np.stack([r["motives"] for r in runs])
        estimates[policy.skill_id] = {
            "payoff_mean": float(payoffs.mean()),
            "payoff_std": float(payoffs.std()),
            "motives_mean": [float(v) for v in motives.mean(axis=0)],
            "motives_std": [float(v) for v in motives.std(axis=0)],
            "episodes": len(runs),
        }
    return estimates


def certify_for_region(
    estimates: dict[str, dict],
    baseline_stats: dict[str, Any],
    region: PriorityRegion,
    epsilon: float | None,
):
    """Certify every policy over one region: admitted if either CDS or PDS admits it."""
    return tuple(
        build_candidate_skill_record_any_gate(
            skill_id=skill_id,
            skill_payoff=est["payoff_mean"],
            skill_motives=est["motives_mean"],
            baseline_stats=baseline_stats,
            baseline_id="idle",
            epsilon=epsilon,
            support_values=np.asarray(region.support_values),
        )
        for skill_id, est in sorted(estimates.items())
    )


def run_comparison(env: Any, policies: Sequence[Any], selector: Any, config: ComparisonConfig) -> dict[str, Any]:
    """Estimate, certify, select with both modes and evaluate on unused seeds."""
    policy_fns = {p.skill_id: p.policy_fn for p in policies}
    idle = IdlePolicy(env, idle_action=0, gamma=config.gamma)
    idle_fn = lambda _obs: idle.get_action(_obs)  # noqa: E731 - fallback when nothing is eligible

    baseline_first = config.seed_ranges()["baseline"][0]
    baseline_stats = idle.run_baseline_episodes(
        num_episodes=config.baseline_episodes, seed=baseline_first, max_steps=config.max_steps
    )
    estimates = estimate_candidates(env, policies, config)

    regions = [PriorityRegion.from_weight_interval(lo, hi) for lo, hi in config.regions]
    candidates = {
        region.name: certify_for_region(estimates, baseline_stats, region, config.epsilon)
        for region in regions
    }

    decisions: list[dict] = []
    episodes: list[dict] = []
    for region in regions:
        for seed in config.seeds("evaluation"):
            obs = initial_observation(env, seed)
            for mode in MODES:
                try:
                    result = selector.select(
                        obs, candidates[region.name], selection_mode=mode, priority_region=region
                    )
                    selected, log = result.selected_skill_id, result.to_log_dict()
                except NoEligibleSkillError as exc:
                    selected, log = None, {"selection_mode": mode, "selected_skill_id": None, "error": str(exc)}
                decisions.append({"region": region.name, "seed": seed, **log})

                outcome = rollout(
                    env,
                    policy_fns[selected] if selected is not None else idle_fn,
                    seed,
                    gamma=config.gamma,
                    max_steps=config.max_steps,
                )
                episodes.append(
                    {
                        "region": region.name,
                        "mode": mode,
                        "seed": seed,
                        "selected_skill_id": selected,
                        "no_selection": selected is None,
                        "landed": outcome["landed"],
                        "crashed": outcome["crashed"],
                        "fuel_use": outcome["fuel_use"],
                        "payoff": outcome["payoff"],
                    }
                )

    return {
        "config": {**asdict(config), "seed_ranges": config.seed_ranges()},
        "baseline": {
            "payoff": baseline_stats["baseline_payoff"],
            "motives": [float(v) for v in baseline_stats["baseline_motives"]],
            "episodes": config.baseline_episodes,
        },
        "estimates": estimates,
        "certification": {
            name: [
                {
                    "skill_id": c.skill_id,
                    "certified": c.is_certified,
                    "gate": c.gate_type,
                    "margin": c.admission_margin,
                }
                for c in records
            ]
            for name, records in candidates.items()
        },
        "decisions": decisions,
        "episodes": episodes,
        "summary": summarize(episodes, [r.name for r in regions]),
    }


def summarize(episodes: list[dict], region_names: Sequence[str]) -> dict[str, Any]:
    """Aggregate evaluation outcomes per region and mode, plus selection changes."""
    summary: dict[str, Any] = {}
    for region in region_names:
        entry: dict[str, Any] = {}
        by_mode = {m: [e for e in episodes if e["region"] == region and e["mode"] == m] for m in MODES}
        for mode, rows in by_mode.items():
            n = len(rows)
            selected: dict[str, int] = {}
            for row in rows:
                key = row["selected_skill_id"] or "none"
                selected[key] = selected.get(key, 0) + 1
            entry[mode] = {
                "episodes": n,
                "landing_rate": sum(r["landed"] for r in rows) / n,
                "crashes": sum(r["crashed"] for r in rows),
                "mean_fuel_use": float(np.mean([r["fuel_use"] for r in rows])),
                "no_selection": sum(r["no_selection"] for r in rows),
                "selected": dict(sorted(selected.items())),
            }
        entry["selection_changes"] = sum(
            a["selected_skill_id"] != b["selected_skill_id"] for a, b in zip(by_mode["mean"], by_mode["robust"])
        )
        summary[region] = entry
    return summary


def render_report(results: dict[str, Any]) -> str:
    """Short Markdown report; estimation evidence and evaluation outcomes are separate."""
    cfg, ranges = results["config"], results["config"]["seed_ranges"]
    lines = [
        "# Mean vs robust skill selection",
        "",
        f"Seeds (disjoint): baseline {ranges['baseline'][0]}-{ranges['baseline'][1]}, "
        f"estimation {ranges['estimation'][0]}-{ranges['estimation'][1]}, "
        f"evaluation {ranges['evaluation'][0]}-{ranges['evaluation'][1]}. "
        f"Gate: CDS or PDS (epsilon {'default' if cfg['epsilon'] is None else cfg['epsilon']}), gamma {cfg['gamma']}.",
        "",
        "## Candidate-estimation evidence (estimation seeds)",
        "",
        "| skill | r_hat | n_hat (" + ", ".join(OBJECTIVES) + ") | " + " | ".join(results["certification"]) + " |",
        "|---|---|---|" + "---|" * len(results["certification"]),
    ]
    for skill_id, est in sorted(results["estimates"].items()):
        cells = []
        for records in results["certification"].values():
            rec = next(r for r in records if r["skill_id"] == skill_id)
            cells.append(rec["gate"] if rec["certified"] else "-")
        n_hat = ", ".join(f"{v:.1f}" for v in est["motives_mean"])
        lines.append(f"| {skill_id} | {est['payoff_mean']:.1f} | {n_hat} | " + " | ".join(cells) + " |")

    lines += [
        "",
        f"## Evaluation outcomes (evaluation seeds, {cfg['eval_episodes']} episodes per cell)",
        "",
        "| region | mode | landing | crashes | fuel use | no selection | selected |",
        "|---|---|---|---|---|---|---|",
    ]
    for region, entry in results["summary"].items():
        for mode in MODES:
            m = entry[mode]
            chosen = ", ".join(f"{k} x{v}" for k, v in m["selected"].items())
            lines.append(
                f"| {region} | {mode} | {m['landing_rate']:.2f} | {m['crashes']} | "
                f"{m['mean_fuel_use']:.1f} | {m['no_selection']} | {chosen} |"
            )

    lines += ["", "## Selection changes and effect of robust", ""]
    better = worse = same = 0
    for region, entry in results["summary"].items():
        d_land = entry["robust"]["landing_rate"] - entry["mean"]["landing_rate"]
        d_crash = entry["robust"]["crashes"] - entry["mean"]["crashes"]
        d_fuel = entry["robust"]["mean_fuel_use"] - entry["mean"]["mean_fuel_use"]
        lines.append(
            f"- {region}: {entry['selection_changes']}/{cfg['eval_episodes']} decisions differ; "
            f"robust - mean: landing {d_land:+.2f}, crashes {d_crash:+d}, fuel use {d_fuel:+.1f}"
        )
        score = (d_land > 0) - (d_land < 0) or (d_crash < 0) - (d_crash > 0)
        better, worse, same = better + (score > 0), worse + (score < 0), same + (score == 0)
    lines += [
        "",
        f"Robust was better in {better}, worse in {worse}, equal in {same} of "
        f"{len(results['summary'])} regions (by landing rate, then crashes).",
        "",
    ]
    return "\n".join(lines)


def write_outputs(results: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(results["config"], indent=2))
    (out / "candidate_estimates.json").write_text(
        json.dumps(
            {
                "baseline": results["baseline"],
                "estimates": results["estimates"],
                "certification": results["certification"],
            },
            indent=2,
        )
    )
    (out / "decisions.jsonl").write_text("".join(json.dumps(d) + "\n" for d in results["decisions"]))
    with open(out / "evaluation_episodes.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results["episodes"][0]))
        writer.writeheader()
        writer.writerows(results["episodes"])
    (out / "summary.json").write_text(json.dumps(results["summary"], indent=2))
    (out / "REPORT.md").write_text(render_report(results))
    return out


def _parse_region(text: str) -> tuple[float, float]:
    low, _, high = text.partition(":")
    return float(low), float(high)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare mean and robust skill selection on MO-LunarLander.")
    parser.add_argument("--seed", type=int, default=42, help="first seed; baseline, estimation and evaluation ranges follow it")
    parser.add_argument("--baseline-episodes", type=int, default=10)
    parser.add_argument("--estimate-episodes", type=int, default=10, help="estimation episodes per policy")
    parser.add_argument("--eval-episodes", type=int, default=20, help="evaluation episodes per region and mode")
    parser.add_argument(
        "--region",
        action="append",
        type=_parse_region,
        metavar="LO:HI",
        help="range of the weight on objective 0 (safety); repeatable. Default: 0:1, 0.2:0.8, 0.6:0.8",
    )
    parser.add_argument("--epsilon", type=float, default=None, help="PDS epsilon; default keeps the gate default")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--policy-set", choices=("default", "extended"), default="default")
    parser.add_argument("--pilot-checkpoint", default="models/pilot_ppo.pt")
    parser.add_argument("--mdn-checkpoint", default="models/lunar_mdn.pth")
    parser.add_argument("--out-dir", default="demo/artifacts/robust_selection")
    parser.add_argument("--smoke", action="store_true", help="tiny run (2 baseline, 2 estimation, 3 evaluation episodes)")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> ComparisonConfig:
    defaults = ComparisonConfig()
    config = ComparisonConfig(
        seed=args.seed,
        baseline_episodes=2 if args.smoke else args.baseline_episodes,
        estimate_episodes=2 if args.smoke else args.estimate_episodes,
        eval_episodes=3 if args.smoke else args.eval_episodes,
        regions=tuple(args.region) if args.region else defaults.regions,
        gamma=args.gamma,
        max_steps=args.max_steps,
        epsilon=args.epsilon,
    )
    return config


def _build_selector(checkpoint: str):
    """Load the MDN selector. Fixed regions override its outputs, so a missing checkpoint is non-fatal."""
    from generator.mdn import MotiveDecompositionNetwork
    from generator.mdn_runtime_selector import MDNRuntimeSelector

    try:
        return MDNRuntimeSelector.from_checkpoint(checkpoint, input_dim=8, num_objectives=2), checkpoint
    except Exception as exc:  # noqa: BLE001 - reported in the console, not silent
        print(f"[warn] MDN checkpoint unavailable ({exc}); using an untrained MDN (regions are fixed).")
        return MDNRuntimeSelector(MotiveDecompositionNetwork(input_dim=8, num_objectives=2)), "untrained"


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = config_from_args(args)

    from data_collector.collect_candidate_sets import (
        build_default_candidate_policies,
        build_extended_candidate_policies,
    )
    from env.lunar_lander_wrapper import SubRepEnv

    env = SubRepEnv(seed=config.seed)
    build = build_extended_candidate_policies if args.policy_set == "extended" else build_default_candidate_policies
    policies = build(env, pilot_checkpoint=args.pilot_checkpoint)
    selector, mdn_source = _build_selector(args.mdn_checkpoint)

    results = run_comparison(env, policies, selector, config)
    results["config"]["mdn_source"] = mdn_source
    results["config"]["policies"] = [p.skill_id for p in policies]
    out = write_outputs(results, args.out_dir)
    env.close()
    print(render_report(results))
    print(f"Artifacts written to {out}/")


if __name__ == "__main__":
    main()
