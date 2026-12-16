"""Analyse a comparison run: per-sequence comparisons, admissions by gate, coverage, controlled examples.

    python -m experiments.lunar_lander_mdn.analyse RUN_DIR [--examples] > RUN_DIR/summary.md

The unit of analysis is the sequence (independent, fresh governor each).

* **Comparisons fixed before the run,** held-out: the primary (`mdn` vs `direct`)
  and the secondary (`mdn` vs `mdn_full_simplex`), on landed rate and mean
  flown fuel per sequence. Each is the paired mean difference, a bootstrap 95 %
  interval and a sign test over the sequences, with the finished evaluation's
  verdict rule: a difference needs an interval that excludes 0 and a sign test
  below 0.05. Beside them, descriptive only, the fuel difference on the starts
  where both arms landed: a crash ends a flight early and spends less fuel.
* **Descriptive, per arm and mode:** results, safety and fuel, admissions by
  gate (PDS only, CVaR only, both), guard rejections, how CVaR-only admissions
  did on the unseen start, selection changes against `direct`, abstentions,
  refusals and support coverage.
* **Controlled examples** (`--examples`, needs the checkpoint): the Securing and
  Self-goal sweeps and the crash-then-recovery trajectory (`examples.py`).

Writes `summary.json` beside the run and prints the Markdown summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.lunar_lander_adaptive.analyse import paired, verdict  # noqa: E402

SAFETY, FUEL = 0, 1
MODES = ("held_out", "same_seed")
RULES = ("Only the primary and secondary comparisons, on landed rate and mean flown fuel per sequence "
         "in held-out mode, carry a verdict: a difference needs a 95 % interval that excludes 0 and a "
         "sign test below 0.05. Every other number is descriptive. The default is not switched by these "
         "results; they are reviewed first.")
METRICS = (
    ("landed_rate", lambda steps: float(np.mean([s["result"] == "landed" for s in steps]))),
    ("mean_flown_fuel", lambda steps: float(np.mean([s["flown_delta_n"][FUEL] for s in steps]))),
)


def by_sequence(steps: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    groups: Dict[int, List[Dict[str, Any]]] = {}
    for step in steps:
        groups.setdefault(int(step["sequence"]), []).append(step)
    return [groups[k] for k in sorted(groups)]


def compare(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Paired per-sequence comparison, a - b."""
    seq_a, seq_b = by_sequence(a), by_sequence(b)
    if [[s["seed"] for s in x] for x in seq_a] != [[s["seed"] for s in x] for x in seq_b]:
        raise ValueError("the two arms did not run the same sequences")
    differing = sum(1 for x, y in zip(seq_a, seq_b)
                    if [s["flown_skill_id"] for s in x] != [s["flown_skill_id"] for s in y])
    out: Dict[str, Any] = {"sequences": len(seq_a), "sequences_flying_different_skills": differing}
    for name, metric in METRICS:
        differences = [metric(x) - metric(y) for x, y in zip(seq_a, seq_b)]
        stats = paired(differences)
        stats["verdict"] = verdict(*stats["interval_95"], stats["sign_test_p"], differing)
        out[name] = stats
    out["landed_only_fuel"] = landed_only_fuel(seq_a, seq_b)
    return out


def landed_only_fuel(seq_a: Sequence[Sequence[Dict[str, Any]]],
                     seq_b: Sequence[Sequence[Dict[str, Any]]]) -> Dict[str, Any]:
    """Fuel difference, a - b, only on the starts where both arms landed. Descriptive: no verdict.

    A crash ends a flight early and spends less fuel, so comparing every flight
    can make an arm that crashes more look more fuel-efficient. Per sequence,
    this averages the difference over the steps where both landed; a sequence
    with no such step is left out. Fuel deltas are negative when fuel is spent,
    so a positive difference means `a` used less.
    """
    per_sequence: List[float] = []
    pooled: List[float] = []
    for x, y in zip(seq_a, seq_b):
        both = [s["flown_delta_n"][FUEL] - t["flown_delta_n"][FUEL]
                for s, t in zip(x, y) if s["result"] == "landed" and t["result"] == "landed"]
        pooled += both
        if both:
            per_sequence.append(float(np.mean(both)))
    out: Dict[str, Any] = {
        "steps_where_both_landed": len(pooled),
        "sequences_with_such_steps": len(per_sequence),
        "pooled_mean_difference": float(np.mean(pooled)) if pooled else None,
    }
    if per_sequence:
        out.update(paired(per_sequence))
    return out


def gate_of(candidate: Dict[str, Any]) -> Optional[str]:
    """How an admitted candidate got in: pds, cvar or both. Without recorded verdicts, PDS admitted it."""
    if not candidate["admitted"]:
        return None
    verdicts = candidate.get("gate_verdicts")
    if not verdicts:
        return "pds"
    pds, cvar = bool(verdicts.get("pds")), bool(verdicts.get("cvar"))
    return "both" if pds and cvar else ("pds" if pds else "cvar")


def describe(steps: Sequence[Dict[str, Any]], direct: Optional[Sequence[Dict[str, Any]]]) -> Dict[str, Any]:
    n = len(steps)
    admitted = [c for s in steps for c in s["candidates"] if c["admitted"]]
    routes = Counter(gate_of(c) for c in admitted)
    cvar_only = [c for c in admitted if gate_of(c) == "cvar"]
    pds_in = [c for c in admitted if gate_of(c) in ("pds", "both")]
    selected = [next(c for c in s["candidates"] if c["skill_id"] == s["selected"]) for s in steps if s["selected"]]
    cvar_selected = [(s, c) for s in steps if s["selected"]
                     for c in s["candidates"] if c["skill_id"] == s["selected"] and gate_of(c) == "cvar"]
    mdn_steps = [s for s in steps if s.get("mdn")]
    out = {
        "decisions": n,
        "results": dict(sorted(Counter(s["result"] for s in steps).items())),
        "landed_rate": float(np.mean([s["result"] == "landed" for s in steps])),
        "mean_flown_safety": float(np.mean([s["flown_delta_n"][SAFETY] for s in steps])),
        "mean_flown_fuel": float(np.mean([s["flown_delta_n"][FUEL] for s in steps])),
        "admissions": {"total": len(admitted), "pds_only": routes.get("pds", 0),
                       "cvar_only": routes.get("cvar", 0), "both": routes.get("both", 0)},
        "guard_rejections": sum(c["task_failure"] for s in steps for c in s["candidates"]),
        "cvar_only_admissions_on_the_unseen_start": dict(sorted(Counter(c["held_out_result"] for c in cvar_only).items())),
        "pds_admissions_on_the_unseen_start": dict(sorted(Counter(c["held_out_result"] for c in pds_in).items())),
        "cvar_only_selections": len(cvar_selected),
        "cvar_only_selections_flown": dict(sorted(Counter(s["result"] for s, _ in cvar_selected).items())),
        "selections": dict(sorted(Counter(c["skill_id"] for c in selected).items())),
        "abstentions": sum(s["selected"] is None for s in steps),
        "refusals": sum(bool(s["mdn"]["refused"]) for s in mdn_steps) if mdn_steps else None,
        "metamo_inside_mdn_region_rate": (float(np.mean([s["mdn"]["metamo_inside_region"] for s in mdn_steps]))
                                          if mdn_steps else None),
        "mdn_mean_inside_own_region_rate": (float(np.mean([s["mdn"]["inside_own_region"] for s in mdn_steps]))
                                            if mdn_steps else None),
    }
    if direct is not None:
        changed = [s["seed"] for s, d in zip(steps, direct) if s["selected"] != d["selected"]]
        out["selection_changes_vs_direct"] = {
            "steps": len(changed),
            "sequences": len({s["sequence"] for s, d in zip(steps, direct) if s["selected"] != d["selected"]}),
            "of_which_cvar_only_picks": sum(1 for s, d in zip(steps, direct) if s["selected"] != d["selected"]
                                            and any(c["skill_id"] == s["selected"] and gate_of(c) == "cvar"
                                                    for c in s["candidates"])),
        }
    return out


def analyse(run_dir: Path, examples: bool = False) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    settings = info["settings_content"]
    summary: Dict[str, Any] = {
        "setup": {k: info.get(k) for k in ("settings", "settings_sha256", "frozen", "commit", "metamo_commit",
                                           "checkpoint", "checkpoint_sha256", "checkpoint_metadata", "split",
                                           "platform", "runtime_seconds")},
        "rules": RULES,
        "modes": {},
    }
    for mode in info["modes"]:
        arms = {arm: json.loads((run_dir / mode / f"{arm}.json").read_text(encoding="utf-8"))["steps"]
                for arm in info["arms"]}
        direct = arms.get("direct")
        entry: Dict[str, Any] = {"arms": {arm: describe(steps, None if arm == "direct" else direct)
                                          for arm, steps in arms.items()}}
        for key in ("primary_comparison", "secondary_comparison"):
            a, b = settings[key]
            if a in arms and b in arms:
                entry[key] = {"arms": [a, b], **compare(arms[a], arms[b])}
        summary["modes"][mode] = entry
    if examples:
        summary["examples"] = controlled_examples(settings)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def controlled_examples(settings: Dict[str, Any]) -> Dict[str, Any]:
    from experiments.lunar_lander_mdn import examples, loop
    from experiments.lunar_lander_mdn.run_comparison import load_checkpoint

    model, _ = load_checkpoint(settings)
    seed = examples.EXAMPLE_START
    cache = loop.build_cache(settings["candidates"], [seed], [], workers=1)
    start = cache.evaluate(seed)
    observation = np.asarray(start[0]["info"]["start_obs"], dtype=np.float64)
    crash, landing = examples.example_outcomes(cache, seed)
    return {
        "start": seed,
        **examples.sweeps(model, settings, observation, start),
        "crash_then_recovery": examples.crash_then_recovery(model, settings, observation, crash, landing),
    }


def markdown(summary: Dict[str, Any]) -> str:
    lines = ["# MetaMo-conditioned MDN: comparison summary", ""]
    setup = summary["setup"]
    lines += [f"- frozen: {setup['frozen']}; split: {setup['split']}; settings sha256 {str(setup['settings_sha256'])[:12]}",
              f"- commit {str(setup['commit'])[:10]}; MetaMo {setup['metamo_commit']}; checkpoint "
              f"{setup['checkpoint']} ({str(setup['checkpoint_sha256'])[:12]}); "
              f"lambda {setup['checkpoint_metadata'].get('lambda')}, kappa {setup['checkpoint_metadata'].get('kappa')}",
              f"- {summary['rules']}", ""]
    for mode, entry in summary["modes"].items():
        lines += [f"## {mode}", ""]
        for key in ("primary_comparison", "secondary_comparison"):
            if key in entry:
                c = entry[key]
                lines += [f"**{key.replace('_', ' ')}: {c['arms'][0]} vs {c['arms'][1]}** "
                          f"({c['sequences']} sequences, {c['sequences_flying_different_skills']} fly differently)", "",
                          "| metric | mean difference | 95 % interval | sign test p | verdict |", "|---|---|---|---|---|"]
                for name, _ in METRICS:
                    s = c[name]
                    p = "n/a" if s["sign_test_p"] is None else f"{s['sign_test_p']:.3f}"
                    lines.append(f"| {name} | {s['mean_difference']:+.3f} | [{s['interval_95'][0]:+.3f}, "
                                 f"{s['interval_95'][1]:+.3f}] | {p} | {s['verdict']} |")
                lo = c["landed_only_fuel"]
                if "mean_difference" in lo:
                    p = "n/a" if lo["sign_test_p"] is None else f"{lo['sign_test_p']:.3f}"
                    lines.append(f"| fuel where both landed ({lo['steps_where_both_landed']} steps) | "
                                 f"{lo['mean_difference']:+.3f} | [{lo['interval_95'][0]:+.3f}, "
                                 f"{lo['interval_95'][1]:+.3f}] | {p} | descriptive |")
                else:
                    lines.append("| fuel where both landed | — | — | — | no start where both landed |")
                lines.append("")
        lines += ["| arm | landed | results | ΔSafety | fuel | admitted (PDS / CVaR only / both) | guard rej. | "
                  "CVaR-only on unseen start | CVaR-only picks | changes vs direct | abstain | refused | MetaMo w in region |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, d in entry["arms"].items():
            a = d["admissions"]
            change = d.get("selection_changes_vs_direct")
            lines.append(
                f"| {arm} | {d['landed_rate']:.2f} | {d['results']} | {d['mean_flown_safety']:+.1f} | "
                f"{d['mean_flown_fuel']:+.1f} | {a['pds_only']} / {a['cvar_only']} / {a['both']} | "
                f"{d['guard_rejections']} | {d['cvar_only_admissions_on_the_unseen_start']} | "
                f"{d['cvar_only_selections']} {d['cvar_only_selections_flown']} | "
                f"{'—' if change is None else str(change['steps']) + ' steps, ' + str(change['sequences']) + ' seq.'} | "
                f"{d['abstentions']} | {'—' if d['refusals'] is None else d['refusals']} | "
                f"{'—' if d['metamo_inside_mdn_region_rate'] is None else format(d['metamo_inside_mdn_region_rate'], '.2f')} |")
        lines.append("")
    if "examples" in summary:
        ex = summary["examples"]
        lines += [f"## Controlled examples (start {ex['start']}, MetaMo's starting state)", ""]
        for name, label in (("securing", "Securing"), ("self_goal", "Self goal")):
            lines += [f"**{label} alone moves**", "",
                      f"| {label} | MetaMo Safety w | MDN mean Safety w | concentration | region | admitted | CVaR only | selected |",
                      "|---|---|---|---|---|---|---|---|"]
            for row in ex[name]:
                lines.append(f"| {row[name]:.3f} | {row['metamo_safety_weight']:.3f} | {row['mdn_safety_weight']:.3f} | "
                             f"{row['mdn_concentration']:.1f} | {[round(v, 3) for v in row['mdn_support']]} | "
                             f"{len(row.get('admitted', []))} | {row.get('cvar_only', [])} | {row.get('selected')} |")
            lines.append("")
        lines += ["**Five crashes, then five landings**", "",
                  "| step | next outcome | Securing | MetaMo Safety w | MDN mean Safety w | concentration | region |",
                  "|---|---|---|---|---|---|---|"]
        for row in ex["crash_then_recovery"]:
            lines.append(f"| {row['step']} | {row['next_outcome']} | {row['securing']:.3f} | "
                         f"{row['metamo_safety_weight']:.3f} | {row['mdn_safety_weight']:.3f} | "
                         f"{row['mdn_concentration']:.1f} | {[round(v, 3) for v in row['mdn_support']]} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--examples", action="store_true", help="add the controlled examples (needs the checkpoint)")
    args = parser.parse_args(argv)
    print(markdown(analyse(args.run_dir, examples=args.examples)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
