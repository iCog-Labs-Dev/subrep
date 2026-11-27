"""Analyse a LunarLander evaluation run: per-arm metrics and paired comparisons.

    python experiments/lunar_lander_adaptive/analyse.py RUN_DIR > RUN_DIR/summary.md

RUN_DIR is what run_evaluation.py wrote. Writes RUN_DIR/summary.json and prints
the same as Markdown. Every number in a report comes from these two files.

Per mode and arm:
  flown results (landed, crashed, timeout), abstentions and the fallback flown,
  mean flown fuel change, admission rate, the CDS / PDS-only split of the
  admissions, reuse success on held-out starts, results per Safety-weight band,
  the ranges of eps, alpha, Securing and the Safety weight, and the selections.

Paired comparisons, per seed (the arms run on the same seeds and candidates):
  the primary comparison named in the settings, then the secondary ones. Each
  reports the mean difference in landed (0/1) and in flown fuel, a 95 %
  bootstrap interval (10 000 resamples, fixed seed), the two-sided sign test,
  and the number of seeds on which the two arms flew different skills.

Rules, fixed before any result is read:
  - a difference is reported as a difference only if its interval excludes 0
    and the sign test is below 0.05;
  - "no measurable difference" is a valid result;
  - a worse result for the adaptive arm is reported as such;
  - with 0 seeds where the arms flew different skills, a comparison is
    uninformative: the arms made the same decisions;
  - secondary comparisons are labelled secondary; nothing is claimed from them alone.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import demo.run_lunar_lander_metamo as lunar_demo  # noqa: E402
from env.lunar_lander_metamo import lunar_lander_epsilon_scale  # noqa: E402
from env.lunar_lander_rollout import NOOP_BASELINE  # noqa: E402
from experiments.lunar_lander_adaptive.arms import METAMO_ARMS  # noqa: E402
from experiments.lunar_lander_adaptive.cache import EpisodeCache  # noqa: E402

FUEL = 1
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
RESULTS = ("landed", "crashed", "timeout", "stopped", "ended")


# --- statistics ------------------------------------------------------------------

def sign_test(differences: Sequence[float]) -> Optional[float]:
    """Two-sided exact sign test on the non-zero differences; None when all are 0."""
    plus = sum(1 for d in differences if d > 0)
    minus = sum(1 for d in differences if d < 0)
    n = plus + minus
    if n == 0:
        return None
    k = min(plus, minus)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def bootstrap_interval(differences: Sequence[float]) -> Tuple[float, float]:
    """95 % percentile interval of the mean, resampling seeds with a fixed RNG."""
    d = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = d[rng.integers(0, len(d), size=(BOOTSTRAP_RESAMPLES, len(d)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Paired per-seed comparison of two arms' steps: a - b."""
    if [s["seed"] for s in a] != [s["seed"] for s in b]:
        raise ValueError("the two arms did not run on the same seeds")
    different = sum(1 for x, y in zip(a, b) if x["flown_skill_id"] != y["flown_skill_id"])
    out: Dict[str, Any] = {"seeds": len(a), "seeds_flying_different_skills": different}
    for name, value in (("landed", lambda s: float(s["result"] == "landed")),
                        ("flown_fuel", lambda s: float(s["flown_delta_n"][FUEL]))):
        diffs = [value(x) - value(y) for x, y in zip(a, b)]
        low, high = bootstrap_interval(diffs)
        p = sign_test(diffs)
        out[name] = {
            "mean_difference": float(np.mean(diffs)),
            "interval_95": [low, high],
            "sign_test_p": p,
            "seeds_better": sum(1 for d in diffs if d > 0),
            "seeds_worse": sum(1 for d in diffs if d < 0),
            "verdict": verdict(low, high, p, different),
        }
    return out


SIGNIFICANCE = 0.05


def verdict(low: float, high: float, p: Optional[float], different: int) -> str:
    """The comparison's verdict, by the rules fixed before any result was read.

    A difference needs both: a 95 % interval that excludes 0, and a sign test
    below SIGNIFICANCE. The percentile bootstrap alone over-claims when only a
    few seeds differ (four seeds that differ in the same direction among fifty
    usually give an interval that excludes 0, at a sign-test p of 0.125).
    """
    if different == 0:
        return "uninformative (same skill on every seed)"
    significant = p is not None and p < SIGNIFICANCE
    if significant and low > 0.0:
        return "higher"
    if significant and high < 0.0:
        return "lower"
    return "no measurable difference"


# --- per-arm metrics ---------------------------------------------------------------

def admission_split(step: Dict[str, Any], key: str = "admitted") -> Tuple[int, int]:
    """(CDS, PDS-only) among the candidates `key` marks admitted.

    The pipeline labels every record PDS, so the split comes from the margin
    Δr + min Δn: at least 0 passes CDS too; below 0 (inside the tolerance) is
    PDS only.
    """
    cds = pds_only = 0
    for c in step["candidates"]:
        if c.get(key):
            if c["pds_margin"] >= 0.0:
                cds += 1
            else:
                pds_only += 1
    return cds, pds_only


def held_out_row(cache: EpisodeCache, skill_id: str, seed: int) -> Dict[str, Any]:
    """A candidate as it scores on held-out start `seed`, in the gate's terms.

    Its own payoff is the baseline's payoff on that start plus its Δr, the
    guard's formula (bridge/epsilon_scale.py). With gamma 1 the baseline's
    payoff is its flight's terminal reward.
    """
    delta_r, delta_n, _ = cache.execute(skill_id, seed)
    baseline_payoff = float(cache.execute(NOOP_BASELINE.skill_id, seed)[2]["terminal_reward"])
    scale = lunar_lander_epsilon_scale()
    return {
        "delta_r": float(delta_r),
        "delta_n": [float(v) for v in delta_n],
        "task_failure": baseline_payoff + float(delta_r) < scale.payoff_floor,
    }


def reuse(steps: Sequence[Dict[str, Any]], cache: EpisodeCache) -> Dict[str, Any]:
    """How certificates issued on seed s hold on the held-out start s + offset."""
    scale = lunar_lander_epsilon_scale()
    selected = [s for s in steps if s.get("selected")]
    admitted = still = 0
    for step in steps:
        for c in step["candidates"]:
            if c.get("admitted"):
                admitted += 1
                row = held_out_row(cache, c["skill_id"], step["execution_seed"])
                still += lunar_demo.pds_admits(row, step["signal"]["epsilon"], scale)
    return {
        "selected_steps": len(selected),
        "selected_that_landed": sum(1 for s in selected if s["result"] == "landed"),
        "admissions": admitted,
        "admissions_the_gate_also_admits_on_the_held_out_start": still,
    }


def band_of(value: float, edges: Sequence[float]) -> str:
    for low, high in zip(edges[:-1], edges[1:]):
        if low <= value < high or (high == edges[-1] and value == high):
            return f"{low:g}-{high:g}"
    return "outside"


def arm_metrics(arm: str, record: Dict[str, Any], mode: str, cache: EpisodeCache,
                bands: Sequence[float]) -> Dict[str, Any]:
    steps = record["steps"]
    results = Counter(s["result"] for s in steps)
    out: Dict[str, Any] = {
        "steps": len(steps),
        # landed, crashed and timeout always; stopped or ended only when they occur.
        "results": {k: results.get(k, 0) for k in RESULTS if k in RESULTS[:3] or results.get(k)},
        "mean_flown_fuel": float(np.mean([s["flown_delta_n"][FUEL] for s in steps])),
        "selections": dict(sorted(Counter(s["selected"] or "-" for s in steps).items())),
    }
    if arm not in METAMO_ARMS:
        return out
    abstained = [s for s in steps if s["selected"] is None]
    out["abstentions"] = {"steps": len(abstained),
                          "fallback_flown": dict(Counter(s["flown_skill_id"] or "nothing" for s in abstained))}
    scored = sum(s["candidate_count"] for s in steps)
    admitted = sum(s["admitted_count"] for s in steps)
    out["admission"] = {"admitted": admitted, "scored": scored,
                        "rate": admitted / scored if scored else None}
    key = "gate_verdict" if arm == "no_certification" else "admitted"
    cds = sum(admission_split(s, key)[0] for s in steps)
    pds_only = sum(admission_split(s, key)[1] for s in steps)
    out["cds_pds_split"] = {"cds": cds, "pds_only": pds_only,
                            "of": "the real gate verdicts" if key == "gate_verdict" else "the admissions"}
    if mode == "held_out" and arm != "no_certification":
        out["reuse"] = reuse(steps, cache)
    per_band: Dict[str, Counter] = {}
    for s in steps:
        per_band.setdefault(band_of(s["signal"]["weights"][0], bands), Counter())[s["result"]] += 1
    out["results_per_safety_band"] = {b: dict(c) for b, c in sorted(per_band.items())}
    eps = [s["signal"]["epsilon"] for s in steps]
    alpha = [s["signal"]["alpha"] for s in steps]
    safety = [s["signal"]["weights"][0] for s in steps]
    securing = [s["modulators"]["securing"] for s in steps if s.get("modulators")]
    out["ranges"] = {"epsilon": [min(eps), max(eps)], "alpha": [min(alpha), max(alpha)],
                     "safety_weight": [min(safety), max(safety)],
                     "securing": [min(securing), max(securing)] if securing else None}
    return out


def comparisons(settings: Dict[str, Any], arms: Sequence[str]) -> List[Tuple[str, str, str]]:
    """(label, a, b) pairs: the primary first, then the secondary ones that were run."""
    a, b = settings["primary_comparison"]
    if a not in arms or b not in arms:
        raise ValueError(f"the run lacks the primary comparison's arms {a!r} and {b!r}")
    pairs = [("primary", a, b)]
    secondary = [("adaptive_weights_fixed_budgets", "fixed"), ("fixed_weights_adaptive_budgets", "fixed"),
                 ("adaptive", "random_certified"), ("adaptive", "no_certification"),
                 ("adaptive", "random_candidate"), ("adaptive", "baseline_policy"), ("adaptive", "ppo")]
    pairs += [("secondary", x, y) for x, y in secondary if x in arms and y in arms and (x, y) != (a, b)]
    return pairs


def analyse(run_dir: Path) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    settings = info["settings_content"]
    cache = EpisodeCache.load(run_dir / "episodes.json")
    bands = settings["safety_weight_bands"]
    out: Dict[str, Any] = {
        "frozen": info["frozen"], "settings_sha256": info["settings_sha256"], "commit": info["commit"],
        "metamo_commit": info["metamo_commit"], "evaluation_seeds": info["evaluation_seeds"],
        "execution_seeds": info["execution_seeds"], "modes": {},
    }
    for mode in info["modes"]:
        records = {arm: json.loads((run_dir / mode / f"{arm}.json").read_text(encoding="utf-8"))
                   for arm in info["arms"]}
        out["modes"][mode] = {
            "arms": {arm: arm_metrics(arm, rec, mode, cache, bands) for arm, rec in records.items()},
            "comparisons": [
                {"kind": kind, "a": a, "b": b, **compare(records[a]["steps"], records[b]["steps"])}
                for kind, a, b in comparisons(settings, info["arms"])
            ],
        }
    return out


# --- Markdown ------------------------------------------------------------------------

def _p(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:.3g}"


def markdown(summary: Dict[str, Any]) -> str:
    seeds, execution = summary["evaluation_seeds"], summary["execution_seeds"]
    lines = [
        "# LunarLander evaluation summary", "",
        f"- frozen settings: **{summary['frozen']}** (sha256 `{summary['settings_sha256'][:16]}`), "
        f"commit `{summary['commit'][:10]}`, MetaMo `{summary['metamo_commit']}`",
        f"- evaluation seeds {seeds[0]}–{seeds[-1]} ({len(seeds)}); held-out starts "
        f"{execution[0]}–{execution[-1]}", "",
    ]
    for mode, data in summary["modes"].items():
        lines += [f"## {mode.replace('_', ' ')}", "",
                  "| Arm | Landed | Crashed | Timeout | Mean flown ΔFuel | Abstained | Admitted / scored | CDS / PDS-only | Selections |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for arm, m in data["arms"].items():
            r = m["results"]
            abstained = str(m["abstentions"]["steps"]) if "abstentions" in m else "—"
            admission = m.get("admission")
            admitted = f"{admission['admitted']}/{admission['scored']}" if admission else "—"
            split = m.get("cds_pds_split")
            cds_pds = f"{split['cds']}/{split['pds_only']}" if split else "—"
            selections = ", ".join(f"{k} {v}" for k, v in m["selections"].items())
            lines.append(
                f"| {arm} | {r.get('landed', 0)} | {r.get('crashed', 0)} | {r.get('timeout', 0)} | "
                f"{m['mean_flown_fuel']:+.1f} | {abstained} | {admitted} | {cds_pds} | {selections} |")
        reuse_rows = [(arm, m["reuse"]) for arm, m in data["arms"].items() if "reuse" in m]
        if reuse_rows:
            lines += ["", "| Arm | Selected skills that landed on the held-out start | Admissions the gate also admits there |",
                      "|---|---|---|"]
            for arm, ru in reuse_rows:
                lines.append(f"| {arm} | {ru['selected_that_landed']}/{ru['selected_steps']} | "
                             f"{ru['admissions_the_gate_also_admits_on_the_held_out_start']}/{ru['admissions']} |")
        lines += ["", "| Comparison | Kind | Seeds flying different skills | Landed: mean diff [95 % CI], p | "
                  "Flown ΔFuel: mean diff [95 % CI], p | Verdict (landed / fuel) |", "|---|---|---|---|---|---|"]
        for c in data["comparisons"]:
            ld, fu = c["landed"], c["flown_fuel"]
            lines.append(
                f"| {c['a']} − {c['b']} | {c['kind']} | {c['seeds_flying_different_skills']}/{c['seeds']} | "
                f"{ld['mean_difference']:+.3f} [{ld['interval_95'][0]:+.3f}, {ld['interval_95'][1]:+.3f}], {_p(ld['sign_test_p'])} | "
                f"{fu['mean_difference']:+.1f} [{fu['interval_95'][0]:+.1f}, {fu['interval_95'][1]:+.1f}], {_p(fu['sign_test_p'])} | "
                f"{ld['verdict']} / {fu['verdict']} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: analyse.py RUN_DIR", file=sys.stderr)
        return 2
    run_dir = Path(args[0])
    summary = analyse(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(markdown(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
