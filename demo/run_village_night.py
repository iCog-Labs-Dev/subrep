"""
Run village nights with SubRep option selection and compare it with two references.

Scenarios:
    calm_dusk       the reference start: dusk at the trading hall
    raid_at_dusk    the same start with a raid already under way
    patrol_at_dusk  the paper's walkthrough (section 5.3): the same start with a
                    pillager patrol at the village edge

Harder scenarios (run with --scenarios), where the best-scoring option is risky:
    wounded_at_dusk         the reference start with the player on three hearts
    wounded_patrol_at_dusk  the walkthrough start with the player on three hearts
    late_night_attack       midnight, with a horde around the village and the road at full danger
    late_night_wounded      the same midnight start with the player on three hearts

Policies:
    subrep       certified selection with the scenario weight schedule
    subrep_mdn   certified selection with MDN weights over the MDN's weight
                 region (falls back to the schedule, and says so, when the
                 checkpoint is missing or incompatible); with --weight-store
                 the region of each partition only grows, kept across runs
    ungated      the schedule's scores with certification ignored
    ungated_mdn  the MDN weights' scores with certification ignored
    wait         the protected-wait baseline only

Every night runs to sunrise, so outcomes are compared at the same moment. For
each scenario and policy the report gives the delivery rate, casualties, player
deaths, raid outcomes, reputation and mean final motives, and how many decisions the gates
changed: decisions where the certified choice differs from the option with the
highest score among all assessed ones. Each scenario also compares every gated
policy with its ungated twin on the same seeds (gates on vs off). For the first SubRep night of each
scenario it also writes the decision timeline (with the gate that admitted each
choice and the option an ungated pick would have taken at that same decision),
the runtime certificates and the paired rollouts behind them.

Usage:
    python -m demo.run_village_night [--nights N] [--model-seeds K] [--mdn-checkpoint PATH]
                                     [--weight-store PATH] [--scenarios NAME ...] [--report-dir DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from certification.metta_storage import CertificateStore
from utils.weight_set_store import WeightSetStore
from village_sim.motives import MOTIVE_NAMES, phi
from village_sim.night import Decision, NightResult, NightRunner, _best_assessed, _should_wait
from village_sim.options import PROTECTED_WAIT
from village_sim.state import TASK_DELIVERED, VillageState, dusk_state
from village_sim.weights import load_weight_model

DEFAULT_REPORT_DIR = Path("demo/artifacts/village")
DEFAULT_MDN_CHECKPOINT = Path("models/village_mdn.pth")
# A Java patrol is a captain plus ceil(local difficulty) pillagers (Minecraft
# wiki, Patrol); a young Normal world sits near local difficulty 1.5 to 2.
PATROL_SIZE = 3


def _raid_at_dusk() -> VillageState:
    state = dusk_state()
    state.raid_active = True
    state.raid_waves_left = 5
    state.raiders = 5
    return state


def _patrol_at_dusk() -> VillageState:
    """The paper's walkthrough start: patrol risk at dusk, before any raid.

    The patrol is present from the first decision rather than arriving in
    early night, so the simulator runs unchanged. In 1.21 killing the captain
    drops an ominous bottle instead of giving Bad Omen, so no raid is primed.
    """
    state = dusk_state()
    state.hostiles = PATROL_SIZE
    return state


# Harder starts, chosen before any comparison was run, where the best-scoring
# option is risky: a sprint's outcome splits between delivery and death.
WOUNDED_HEALTH = 6.0  # three hearts: two road hits at night can kill
LATE_NIGHT_TICK = 18000  # midnight, when the road's danger is at its full ramp
NIGHT_HORDE = 6  # hostiles around the village at midnight


def _wounded_at_dusk() -> VillageState:
    state = dusk_state()
    state.player_health = WOUNDED_HEALTH
    return state


def _wounded_patrol_at_dusk() -> VillageState:
    state = _patrol_at_dusk()
    state.player_health = WOUNDED_HEALTH
    return state


def _late_night_attack() -> VillageState:
    state = dusk_state()
    state.world_tick = LATE_NIGHT_TICK
    state.hostiles = NIGHT_HORDE
    return state


def _late_night_wounded() -> VillageState:
    state = _late_night_attack()
    state.player_health = WOUNDED_HEALTH
    return state


SCENARIOS = {"calm_dusk": dusk_state, "raid_at_dusk": _raid_at_dusk, "patrol_at_dusk": _patrol_at_dusk}
HARD_SCENARIOS = {
    "wounded_at_dusk": _wounded_at_dusk,
    "wounded_patrol_at_dusk": _wounded_patrol_at_dusk,
    "late_night_attack": _late_night_attack,
    "late_night_wounded": _late_night_wounded,
}
ALL_SCENARIOS = {**SCENARIOS, **HARD_SCENARIOS}
POLICIES = ("subrep", "subrep_mdn", "ungated", "ungated_mdn", "wait")
# Each gated policy and its ungated twin: same weights and seeds, gates on and off.
GATE_PAIRS = (("subrep", "ungated"), ("subrep_mdn", "ungated_mdn"))


def _ungated_choice(decision: Decision) -> str:
    """The best option under the decision's recorded selection rule, if it beats waiting.

    Mirrors the ungated branch of ``NightRunner.run``.
    """
    option_id, score = _best_assessed(list(decision.assessments), decision.selection_rule)
    assessment = next((a for a in decision.assessments if a.option_id == option_id), None)
    baseline_robust_score = None if assessment is None else assessment.baseline_robust_score
    return (
        PROTECTED_WAIT.option_id
        if _should_wait(decision.selection_rule, score, baseline_robust_score)
        else option_id
    )


REGIONAL_NOTE = ("Certificates marked regional were judged at the worst case over the MDN weight region W_x, "
                 "not over every possible weighting; full simplex means every weighting.")


def weights_over(support_values) -> str:
    """Which weightings a decision's certificates cover: the MDN region W_x, or the whole simplex."""
    return "full simplex" if support_values is None else "regional W_x"


def _chosen_gate(decision: Decision) -> str:
    gates = {a.option_id: a.gate for a in decision.assessments}
    return gates.get(decision.chosen) or ""


def _summarise(results: list[NightResult]) -> dict:
    finals = np.array([phi(r.final_state) for r in results])
    chosen = Counter(d.chosen for r in results for d in r.decisions if d.chosen != PROTECTED_WAIT.option_id)
    return {
        "nights": len(results),
        "delivered_rate": float(np.mean([r.task_status == TASK_DELIVERED for r in results])),
        "mean_casualties": float(np.mean([r.casualties for r in results])),
        "player_deaths": sum(r.final_state.player_health <= 0.0 for r in results),
        "raid_outcomes": dict(sorted(Counter(r.final_state.raid_outcome for r in results).items())),
        "mean_final_reputation": float(np.mean([r.final_state.reputation for r in results])),
        "mean_final_phi": dict(zip(MOTIVE_NAMES, (float(v) for v in finals.mean(axis=0)))),
        "options_run": dict(sorted(chosen.items())),
        "decisions": sum(len(r.decisions) for r in results),
        "gate_changed_decisions": sum(d.chosen != _ungated_choice(d) for r in results for d in r.decisions),
        "certificates": sum(len(r.certificates) for r in results),
        "regional_certificates": sum(c.weight_region_type == "MDN_WX" for r in results for c in r.certificates),
    }


def gate_comparison(cells: dict) -> dict:
    """Each gated policy against its ungated twin in one scenario: what switching the gates on changed."""
    return {
        gated: {
            "ungated": ungated,
            "delivered_rate": (cells[gated]["delivered_rate"], cells[ungated]["delivered_rate"]),
            "mean_casualties": (cells[gated]["mean_casualties"], cells[ungated]["mean_casualties"]),
            "player_deaths": (cells[gated]["player_deaths"], cells[ungated]["player_deaths"]),
            "gate_changed_decisions": cells[gated]["gate_changed_decisions"],
            "decisions": cells[gated]["decisions"],
        }
        for gated, ungated in GATE_PAIRS
    }


def _gate_comparison_markdown(comparison: dict) -> list[str]:
    lines = ["#### Gates on vs off, same seeds", "",
             "| Gates on | Gates off | Delivered on / off | Villager deaths per night on / off "
             "| Player deaths on / off | Decisions the gates changed |",
             "|---|---|---|---|---|---|"]
    for gated, row in comparison.items():
        (d_on, d_off), (c_on, c_off), (p_on, p_off) = (row["delivered_rate"], row["mean_casualties"],
                                                       row["player_deaths"])
        lines.append(f"| {gated} | {row['ungated']} | {d_on:.0%} / {d_off:.0%} | {c_on:.2f} / {c_off:.2f} "
                     f"| {p_on} / {p_off} | {row['gate_changed_decisions']}/{row['decisions']} |")
    return lines


def _timeline_markdown(night: NightResult) -> list[str]:
    lines = [
        "| Tick | Situation | Admitted | Chosen | Gate | Weights over | Ungated pick | Score | Steps | Events |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in night.decisions:
        if d.chosen == PROTECTED_WAIT.option_id and not d.assessments and not d.events:
            continue
        admitted = ", ".join(a.option_id.removesuffix("_v1") for a in d.assessments if a.gate) or "none"
        score = "" if d.score is None else f"{d.score:.3f}"
        lines.append(f"| {d.world_tick} | {d.partition} | {admitted} | {d.chosen.removesuffix('_v1')} "
                     f"| {_chosen_gate(d)} | {weights_over(d.support_values)} | {_ungated_choice(d).removesuffix('_v1')} "
                     f"| {score} | {d.steps} | {', '.join(d.events)} |")
    return lines


def _write_night_artifacts(night: NightResult, report_dir: Path, scenario: str) -> None:
    (report_dir / f"night_{scenario}.json").write_text(json.dumps(night.to_dict(), indent=2) + "\n", encoding="utf-8")
    store = CertificateStore()
    for cert in night.certificates:
        store.add(cert)
    store.save_to_file(report_dir / f"night_{scenario}_certificates.metta")
    lines = (json.dumps(record, sort_keys=True) for record in night.evidence)
    (report_dir / f"night_{scenario}_evidence.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_comparison(
    nights: int = 10,
    report_dir: Path | None = None,
    *,
    model_seeds: int = 30,
    mdn_checkpoint: Path | None = DEFAULT_MDN_CHECKPOINT,
    weight_store: Path | None = None,
    scenarios: tuple[str, ...] | None = None,
    verbose: bool = True,
) -> dict:
    """Run each scenario (by default ``SCENARIOS``) under every policy and write the night report.

    With ``weight_store``, subrep_mdn certifies over regions that only grow per
    partition; the store is loaded from that file when it exists and saved back
    after the run. The report records the file's sha256 from before the run,
    because the nights depend on what the store already held.
    """
    scenarios = tuple(SCENARIOS) if scenarios is None else tuple(scenarios)
    unknown = [name for name in scenarios if name not in ALL_SCENARIOS]
    if not scenarios or unknown:
        raise ValueError(f"scenarios must be a non-empty choice from {sorted(ALL_SCENARIOS)}, got {list(scenarios)}")
    report_dir = Path(report_dir or DEFAULT_REPORT_DIR)
    report_dir.mkdir(parents=True, exist_ok=True)
    mdn_weights, mdn_fallback = load_weight_model(mdn_checkpoint)
    store, store_sha256 = None, None
    if weight_store is not None:
        weight_store = Path(weight_store)
        if weight_store.exists():
            store_sha256 = hashlib.sha256(weight_store.read_bytes()).hexdigest()
            store = WeightSetStore.load(weight_store)
        else:
            store = WeightSetStore(num_objectives=len(MOTIVE_NAMES))
    runners = {
        "subrep": dict(gated=True),
        "subrep_mdn": dict(gated=True, weight_model=mdn_weights, weight_store=store),
        "ungated": dict(gated=False),
        "ungated_mdn": dict(gated=False, weight_model=mdn_weights),
        "wait": dict(options=()),
    }
    report: dict = {
        "nights_per_cell": nights,
        "model_seeds": model_seeds,
        "mdn_checkpoint": None if mdn_checkpoint is None else str(mdn_checkpoint),
        "mdn_fallback": mdn_fallback,
        "weight_store": None if weight_store is None else str(weight_store),
        "weight_store_sha256_before": store_sha256,
        "scenarios": {},
        "gate_comparison": {},
    }
    markdown = ["# Village night report", "",
                f"{nights} nights per scenario and policy; {model_seeds} paired rollouts per option "
                "at each decision; every night runs to sunrise.", "", REGIONAL_NOTE, ""]
    if mdn_fallback:
        markdown += [f"**subrep_mdn fell back to the scenario schedule:** {mdn_fallback}", ""]

    for scenario in scenarios:
        make_start = ALL_SCENARIOS[scenario]
        markdown += [f"## Scenario: {scenario}", "",
                     "| Policy | Delivered | Casualties | Player deaths | Raid outcomes | Reputation | Gate changed "
                     "| Regional certificates | " + " | ".join(MOTIVE_NAMES) + " |",
                     "|---|---|---|---|---|---|---|---|" + "---|" * len(MOTIVE_NAMES)]
        report["scenarios"][scenario] = {}
        first_subrep: NightResult | None = None
        for policy in POLICIES:
            runner = NightRunner(model_seeds=model_seeds, **runners[policy])
            results = [runner.run(seed, start=make_start()) for seed in range(nights)]
            summary = _summarise(results)
            report["scenarios"][scenario][policy] = summary
            if policy == "subrep":
                first_subrep = results[0]
            raids = ", ".join(f"{k} {v}" for k, v in summary["raid_outcomes"].items())
            motives = " | ".join(f"{v:.3f}" for v in summary["mean_final_phi"].values())
            markdown.append(f"| {policy} | {summary['delivered_rate']:.0%} | {summary['mean_casualties']:.2f} "
                            f"| {summary['player_deaths']} | {raids} | {summary['mean_final_reputation']:.2f} "
                            f"| {summary['gate_changed_decisions']}/{summary['decisions']} "
                            f"| {summary['regional_certificates']}/{summary['certificates']} | {motives} |")
            if verbose:
                print(f"{scenario:13s} {policy:8s} delivered {summary['delivered_rate']:.0%}  "
                      f"casualties {summary['mean_casualties']:.2f}  raids {summary['raid_outcomes']}  "
                      f"options {summary['options_run']}")

        comparison = gate_comparison(report["scenarios"][scenario])
        report["gate_comparison"][scenario] = comparison
        markdown += [""] + _gate_comparison_markdown(comparison)
        _write_night_artifacts(first_subrep, report_dir, scenario)
        markdown += ["", f"### First SubRep night: {first_subrep.task_status}, "
                     f"{first_subrep.casualties} casualties, raid {first_subrep.final_state.raid_outcome}", ""]
        markdown += _timeline_markdown(first_subrep) + [""]

    if store is not None:
        store.save(weight_store)
    report_json = report_dir / "night_report.json"
    report_md = report_dir / "night_report.md"
    report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_md.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    if verbose:
        print(f"report: {report_md}")
    return {"report": report, "report_json": report_json, "report_md": report_md, "report_dir": report_dir}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nights", type=int, default=10)
    parser.add_argument("--model-seeds", type=int, default=30)
    parser.add_argument("--mdn-checkpoint", type=Path, default=DEFAULT_MDN_CHECKPOINT)
    parser.add_argument("--weight-store", type=Path, default=None,
                        help="keep subrep_mdn's weight regions in this JSON file so they only grow")
    parser.add_argument("--scenarios", nargs="+", choices=sorted(ALL_SCENARIOS), default=None,
                        help="the scenarios to run (default: " + ", ".join(SCENARIOS) + ")")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR,
                        help="where to write the report; use a fresh folder to keep earlier reports")
    args = parser.parse_args()
    run_comparison(nights=args.nights, report_dir=args.report_dir, model_seeds=args.model_seeds,
                   mdn_checkpoint=args.mdn_checkpoint, weight_store=args.weight_store, scenarios=None if args.scenarios is None else tuple(args.scenarios))
