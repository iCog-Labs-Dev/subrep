"""Analyse a LunarLander evaluation run: per-arm metrics and paired comparisons.

    python experiments/lunar_lander_adaptive/analyse.py RUN_DIR > RUN_DIR/summary.md

RUN_DIR is what run_evaluation.py wrote. Writes RUN_DIR/summary.json and prints
the same as Markdown. Every number in a report comes from these two files.

The setup: the settings, the candidates, the seeds, the episodes in the cache,
the runtime, both commits, and the platform the episodes were flown on.

Per mode and arm:
  outcomes: flown results; mean flown Δr, ΔSafety, ΔFuel and episode length;
    abstentions and the fallback flown;
  admissions: the rate, the CDS / PDS-only split, and the rejections by the
    task-failure guard and by PDS;
  what changed decisions: picks the weights changed (against the fixed
    starting weights), admissions and picks the budget changed (against the
    fixed eps), picks certification changed (against the best of all
    candidates), and the steps where the budgets sat at their bounds;
  selection quality: results and selections per Safety-weight band, the score
    gap to the runner-up, and regret against the best skill on the start flown;
  certificates as predictions: the selected skill's certified outcome against
    its flown one; on held-out starts, reuse in both directions and per skill;
  MetaMo: the feedback it received and its modulators;
  the MDN and CVaR side report: each gate's admissions, and where they differ.

Paired comparisons, per seed (the arms run on the same seeds and candidates):
  the primary comparison named in the settings, then the secondary ones. Each
  reports the mean difference in landed (0/1) and in flown fuel, a 95 %
  bootstrap interval (10 000 resamples, fixed seed), the two-sided sign test,
  the number of seeds on which the two arms flew different skills, and those
  seeds. The flown Δr and ΔSafety are compared the same way, as descriptive
  numbers with no verdict.

Same-seed against held-out, per arm: landed, flown fuel and flown Δr.

Rules, fixed before any result is read:
  - only landed and flown fuel carry a verdict; every other number is descriptive;
  - a difference is reported as a difference only if its interval excludes 0
    and the sign test is below 0.05;
  - "no measurable difference" is a valid result;
  - a worse result for the adaptive arm is reported as such;
  - with 0 seeds where the arms flew different skills, a comparison is
    uninformative: the arms made the same decisions;
  - secondary comparisons are labelled secondary; nothing is claimed from them alone.

Added after the run (STATISTICS_NOTE): in the arms whose governor is MetaMo,
each step depends on the outcomes before it, so an arm's steps are one
connected sequence. The intervals and sign tests treat steps as independent,
so every comparison involving such an arm is marked exploratory
(`connected_steps`, `exploratory`). The verdicts are computed exactly as before.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import demo.run_lunar_lander_metamo as lunar_demo  # noqa: E402
from bridge.budget import BudgetCoefficients, alpha_bounds  # noqa: E402
from env.lunar_lander_metamo import lunar_lander_epsilon_scale  # noqa: E402
from env.lunar_lander_rollout import NOOP_BASELINE  # noqa: E402
from experiments.lunar_lander_adaptive.arms import FEEDBACK_ARMS, METAMO_ARMS  # noqa: E402
from experiments.lunar_lander_adaptive.cache import EpisodeCache  # noqa: E402
from library.skill_selector import score_skill_entry  # noqa: E402

SAFETY = 0
FUEL = 1
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
RESULTS = ("landed", "crashed", "timeout", "stopped", "ended")
COEFFICIENTS = BudgetCoefficients()
RULES = ("Only landed and flown fuel carry a verdict: a difference needs a 95 % interval that "
         "excludes 0 and a sign test below 0.05. Every other number is descriptive.")
# Added after the run. The verdicts above are computed as before; this says how far they reach.
STATISTICS_NOTE = (
    "In the arms whose governor is MetaMo (" + ", ".join(FEEDBACK_ARMS) + "), each step's weights "
    "and budgets depend on the outcomes of the steps before it, so an arm's steps form one connected "
    "sequence, not independent trials. The intervals and sign tests treat the steps as independent, "
    "so every comparison involving one of these arms is exploratory: it describes this run, not a "
    "test across independent repetitions. A null result stays null; a difference is not established "
    "by its p-value alone.")


def connected_steps(a: str, b: str) -> bool:
    """Whether a comparison of arms a and b involves an arm whose steps form one connected sequence."""
    return a in FEEDBACK_ARMS or b in FEEDBACK_ARMS
# The arms whose pick is the best score among their admitted skills (no_certification: among all).
ARGMAX_ARMS = ("adaptive", "fixed", "adaptive_weights_fixed_budgets", "fixed_weights_adaptive_budgets",
               "no_certification")
# Arms whose weights, or whose eps and alpha, are held at the fixed signal.
FIXED_WEIGHT_ARMS = ("fixed", "fixed_weights_adaptive_budgets")
FIXED_BUDGET_ARMS = ("fixed", "adaptive_weights_fixed_budgets")
FEEDBACK = ("risk", "novelty", "conduciveness", "effort")
MODULATORS = ("securing", "threshold", "approach")
TOLERANCE = 1e-9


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


def paired(differences: Sequence[float]) -> Dict[str, Any]:
    """Mean difference, its 95 % interval, the sign test, and the seeds on each side."""
    low, high = bootstrap_interval(differences)
    return {
        "mean_difference": float(np.mean(differences)),
        "interval_95": [low, high],
        "sign_test_p": sign_test(differences),
        "seeds_better": sum(1 for d in differences if d > 0),
        "seeds_worse": sum(1 for d in differences if d < 0),
    }


# The metrics a verdict is drawn on, fixed before the run, and the descriptive ones.
VERDICT_METRICS: Tuple[Tuple[str, Callable[[Dict[str, Any]], float]], ...] = (
    ("landed", lambda s: float(s["result"] == "landed")),
    ("flown_fuel", lambda s: float(s["flown_delta_n"][FUEL])),
)
DESCRIPTIVE_METRICS: Tuple[Tuple[str, Callable[[Dict[str, Any]], float]], ...] = (
    ("flown_delta_r", lambda s: float(s["flown_delta_r"])),
    ("flown_safety", lambda s: float(s["flown_delta_n"][SAFETY])),
)


def compare(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Paired per-seed comparison of two arms' steps: a - b."""
    if [s["seed"] for s in a] != [s["seed"] for s in b]:
        raise ValueError("the two arms did not run on the same seeds")
    different = sum(1 for x, y in zip(a, b) if x["flown_skill_id"] != y["flown_skill_id"])
    out: Dict[str, Any] = {"seeds": len(a), "seeds_flying_different_skills": different}
    for name, value in VERDICT_METRICS:
        stats = paired([value(x) - value(y) for x, y in zip(a, b)])
        low, high = stats["interval_95"]
        stats["verdict"] = verdict(low, high, stats["sign_test_p"], different)
        out[name] = stats
    # Every recorded step has its flown Δr; hand-built steps in a test may not.
    if all("flown_delta_r" in s for s in (*a, *b)):
        out["descriptive"] = {name: paired([value(x) - value(y) for x, y in zip(a, b)])
                              for name, value in DESCRIPTIVE_METRICS}
    out["differing_seeds"] = [
        {"seed": x["seed"], "a": x["flown_skill_id"], "b": y["flown_skill_id"],
         "a_result": x["result"], "b_result": y["result"],
         "fuel_difference": float(x["flown_delta_n"][FUEL]) - float(y["flown_delta_n"][FUEL])}
        for x, y in zip(a, b) if x["flown_skill_id"] != y["flown_skill_id"]
    ]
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


def _stats(values: Sequence[float]) -> Optional[Dict[str, float]]:
    if not values:
        return None
    return {"min": float(min(values)), "mean": float(np.mean(values)), "max": float(max(values))}


def _range(values: Sequence[float]) -> Optional[List[float]]:
    return [float(min(values)), float(max(values))] if values else None


# --- selection, recomputed ------------------------------------------------------------

def score(candidate: Dict[str, Any], weights: Sequence[float]) -> float:
    """Δr + w·Δn, SubRep's own scalarization (library/skill_selector.py)."""
    entry = SimpleNamespace(delta_r=candidate["delta_r"], delta_n=candidate["delta_n"])
    return score_skill_entry(entry, np.asarray(weights, dtype=np.float64))


def best(candidates: Sequence[Dict[str, Any]], weights: Sequence[float]) -> Optional[str]:
    """The controller's pick: the highest score, ties to the lowest skill id (bridge/controller.py, `select`)."""
    chosen: Optional[str] = None
    top: Optional[float] = None
    for c in candidates:
        value = score(c, weights)
        if top is None or value > top or (value == top and c["skill_id"] < chosen):
            chosen, top = c["skill_id"], value
    return chosen


def admitted_at(step: Dict[str, Any], epsilon: float, scale: Any) -> List[Dict[str, Any]]:
    """The candidates the PDS gate admits at `epsilon`, guard included (the demo's `pds_admits`)."""
    return [c for c in step["candidates"] if lunar_demo.pds_admits(c, epsilon, scale)]


def own_admitted(step: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The candidates the arm itself treated as admitted (no_certification: all of them)."""
    return [c for c in step["candidates"] if c.get("admitted")]


def gate_admitted(step: Dict[str, Any], arm: str) -> List[Dict[str, Any]]:
    """The candidates the real gates admitted (no_certification keeps them as `gate_verdict`)."""
    key = "gate_verdict" if arm == "no_certification" else "admitted"
    return [c for c in step["candidates"] if c.get(key)]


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
    """How certificates issued on seed s hold on the held-out start s + offset, both ways and per skill."""
    scale = lunar_lander_epsilon_scale()
    selected = [s for s in steps if s.get("selected")]
    admitted = still = rejected = would_admit = 0
    per_skill: Dict[str, Dict[str, int]] = {}
    for step in steps:
        for c in step["candidates"]:
            row = held_out_row(cache, c["skill_id"], step["execution_seed"])
            there = bool(lunar_demo.pds_admits(row, step["signal"]["epsilon"], scale))
            entry = per_skill.setdefault(c["skill_id"], {
                "admitted": 0, "still_admitted": 0, "rejected": 0, "admitted_there_after_rejection": 0,
                "selected": 0, "selected_landed": 0})
            if c.get("admitted"):
                admitted += 1
                still += there
                entry["admitted"] += 1
                entry["still_admitted"] += there
            else:
                rejected += 1
                would_admit += there
                entry["rejected"] += 1
                entry["admitted_there_after_rejection"] += there
        if step.get("selected"):
            entry = per_skill[step["selected"]]
            entry["selected"] += 1
            entry["selected_landed"] += step["result"] == "landed"
    return {
        "selected_steps": len(selected),
        "selected_that_landed": sum(1 for s in selected if s["result"] == "landed"),
        "admissions": admitted,
        "admissions_the_gate_also_admits_on_the_held_out_start": still,
        "rejections": rejected,
        "rejections_the_gate_would_admit_on_the_held_out_start": would_admit,
        "per_skill": dict(sorted(per_skill.items())),
    }


def band_of(value: float, edges: Sequence[float]) -> str:
    for low, high in zip(edges[:-1], edges[1:]):
        if low <= value < high or (high == edges[-1] and value == high):
            return f"{low:g}-{high:g}"
    return "outside"


def outcome(steps: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Means of the flown episodes."""
    return {
        "mean_flown_delta_r": float(np.mean([s["flown_delta_r"] for s in steps])),
        "mean_flown_safety": float(np.mean([s["flown_delta_n"][SAFETY] for s in steps])),
        "mean_flown_fuel": float(np.mean([s["flown_delta_n"][FUEL] for s in steps])),
        "mean_flown_steps": float(np.mean([s["flown_steps"] for s in steps])),
    }


def decisions(arm: str, record: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    """What changed this arm's decisions, step by step.

    None marks a count that is 0 by construction in this arm: the weights in
    an arm whose weights are fixed, the budget in an arm whose budget is fixed
    or that admits everything, and any pick of the random-certified arm,
    which does not take the best score.
    """
    steps = record["steps"]
    scale = lunar_lander_epsilon_scale()
    fixed = settings["fixed_signal"]
    fixed_weights = fixed["weights"]
    fixed_epsilon = float(fixed["epsilon"])
    argmax = arm in ARGMAX_ARMS

    out: Dict[str, Any] = {}
    if argmax and arm not in FIXED_WEIGHT_ARMS:
        out["picks_changed_by_weights"] = sum(
            1 for s in steps
            if best(own_admitted(s), s["signal"]["weights"]) != best(own_admitted(s), fixed_weights))
    else:
        out["picks_changed_by_weights"] = None

    if arm in FIXED_BUDGET_ARMS or arm == "no_certification":
        out["epsilon"] = None
    else:
        gained = lost = picks = 0
        for s in steps:
            now = admitted_at(s, s["signal"]["epsilon"], scale)
            base = admitted_at(s, fixed_epsilon, scale)
            now_ids = {c["skill_id"] for c in now}
            base_ids = {c["skill_id"] for c in base}
            gained += len(now_ids - base_ids)
            lost += len(base_ids - now_ids)
            picks += best(now, s["signal"]["weights"]) != best(base, s["signal"]["weights"])
        out["epsilon"] = {
            "against_epsilon": fixed_epsilon,
            "eps_sensitive_steps": record["summary"].get("eps_sensitive_steps"),
            "admissions_gained": gained,
            "admissions_lost": lost,
            "picks_changed": picks if argmax else None,
        }

    # The best of all candidates against the best the real gates admitted.
    out["picks_changed_by_certification"] = (
        sum(1 for s in steps
            if best(s["candidates"], s["signal"]["weights"]) != best(gate_admitted(s, arm), s["signal"]["weights"]))
        if argmax else None
    )
    if arm == "no_certification":
        out["flew_a_skill_the_gates_rejected"] = sum(
            1 for s in steps if s["selected"] and not next(
                c for c in s["candidates"] if c["skill_id"] == s["selected"])["gate_verdict"])

    verdict_key = "gate_verdict" if arm == "no_certification" else "admitted"
    rejected = [c for s in steps for c in s["candidates"] if not c.get(verdict_key)]
    guard = sum(1 for c in rejected if c.get("task_failure", False))
    out["rejections"] = {"task_failure_guard": guard, "pds": len(rejected) - guard,
                         "task_failures_total": record["summary"].get("task_failures_total")}

    eps = [s["signal"]["epsilon"] for s in steps]
    alpha = [s["signal"]["alpha"] for s in steps]
    alpha_floor, alpha_max = alpha_bounds(COEFFICIENTS, int(settings["cvar_samples"]))

    def at(values: Sequence[float], bound: float) -> int:
        return sum(1 for v in values if math.isclose(v, bound, abs_tol=TOLERANCE))

    out["budget_bounds"] = {
        "epsilon_zero": at(eps, 0.0),
        "epsilon_max": at(eps, COEFFICIENTS.epsilon_max),
        "alpha_floor": at(alpha, alpha_floor),
        "alpha_max": at(alpha, alpha_max),
        "bounds": {"epsilon": [0.0, COEFFICIENTS.epsilon_max], "alpha": [alpha_floor, alpha_max]},
    }
    return out


def score_gap(steps: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The best admitted score minus the runner-up's, over steps with two or more admitted."""
    gaps: List[float] = []
    single = 0
    for s in steps:
        scores = sorted((score(c, s["signal"]["weights"]) for c in own_admitted(s)), reverse=True)
        if len(scores) >= 2:
            gaps.append(scores[0] - scores[1])
        elif len(scores) == 1:
            single += 1
    return {
        "steps_with_two_or_more": len(gaps),
        "steps_with_one": single,
        "min": float(min(gaps)) if gaps else None,
        "median": float(np.median(gaps)) if gaps else None,
        "max": float(max(gaps)) if gaps else None,
    }


def regret(steps: Sequence[Dict[str, Any]], cache: EpisodeCache, fixed_weights: Sequence[float]) -> Dict[str, Any]:
    """The best score on the start flown minus the flown skill's score, under the step's weights.

    The reference is the best candidate on that start that does not fail the
    task (the guard's own rule), or the noop baseline, which scores 0 against
    itself. The policy arms have no weights and are scored with the fixed
    starting weights. Regret is below 0 only when an arm flew a skill that
    fails the task yet scores above every skill that does not.
    """
    values: List[float] = []
    for s in steps:
        weights = s["signal"]["weights"] if "signal" in s else fixed_weights
        start = s.get("execution_seed", s["seed"])
        reference = 0.0
        for skill_id in cache.data["candidate_ids"]:
            if skill_id == NOOP_BASELINE.skill_id:
                continue
            row = held_out_row(cache, skill_id, start)
            if not row["task_failure"]:
                reference = max(reference, score(row, weights))
        flown = score({"delta_r": s["flown_delta_r"], "delta_n": s["flown_delta_n"]}, weights)
        values.append(reference - flown)
    return {
        "mean": float(np.mean(values)),
        "max": float(max(values)),
        "min": float(min(values)),
        "steps_with_regret": sum(1 for v in values if v > TOLERANCE),
        "steps_below_zero": sum(1 for v in values if v < -TOLERANCE),
        "weights": "each step's own" if steps and "signal" in steps[0] else "the fixed starting weights",
    }


def prediction(steps: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The selected skill's certified outcome against its flown one.

    On the same seed the two are the same episode, so every error is 0. On a
    held-out start the certificate is a prediction.
    """
    errors: List[Tuple[float, float, float]] = []
    landing_lost = landing_gained = 0
    for s in steps:
        if not s.get("selected"):
            continue
        cert = next(c for c in s["candidates"] if c["skill_id"] == s["selected"])
        errors.append((abs(cert["delta_r"] - s["flown_delta_r"]),
                       abs(cert["delta_n"][SAFETY] - s["flown_delta_n"][SAFETY]),
                       abs(cert["delta_n"][FUEL] - s["flown_delta_n"][FUEL])))
        landed = s["result"] == "landed"
        landing_lost += bool(cert.get("landing_success")) and not landed
        landing_gained += (not cert.get("landing_success")) and landed
    columns = list(zip(*errors)) if errors else [(), (), ()]
    return {
        "selected_steps": len(errors),
        "mean_abs_error": {name: float(np.mean(col)) if col else None
                           for name, col in zip(("delta_r", "safety", "fuel"), columns)},
        "max_abs_error": {name: float(max(col)) if col else None
                          for name, col in zip(("delta_r", "safety", "fuel"), columns)},
        "certified_landing_flown_not": landing_lost,
        "certified_no_landing_flown_landed": landing_gained,
    }


def metamo_dynamics(steps: Sequence[Dict[str, Any]], summary: Dict[str, Any]) -> Dict[str, Any]:
    """The feedback MetaMo received and its modulators; None where the fixed arm has neither."""
    feedback = [s["feedback"] for s in steps if s.get("feedback")]
    modulators = [s["modulators"] for s in steps if s.get("modulators")]
    return {
        "feedback": None if not feedback else {
            **{k: _stats([f[k] for f in feedback]) for k in FEEDBACK},
            "steps_fed_back_not_admitted": sum(1 for f in feedback if not f["admitted"]),
        },
        "modulators": None if not modulators else {k: _range([m[k] for m in modulators]) for k in MODULATORS},
        "securing_saturated_at_step": summary.get("securing_saturated_at_step"),
        "final_modulators": summary.get("final_modulators"),
    }


def mdn_cvar(arm: str, steps: Sequence[Dict[str, Any]], summary: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The MDN and CVaR side report, when the run recorded it.

    The recorded disagreements compare the reported PDS verdict with the
    arm's own decision. The no-certification arm admits everything by
    construction, so for it the comparison is with the real gate verdicts.
    """
    if not steps or "mdn" not in steps[0]:
        return None
    disagreements = (
        sum(1 for s in steps for c in s["candidates"] if bool(c["gate_verdict"]) != bool(c["pds_admitted"]))
        if arm == "no_certification" else summary.get("verdict_disagreements")
    )
    return {
        "gate_admitted_totals": summary.get("gate_admitted_totals"),
        "cvar_admits_pds_rejects": sum(1 for s in steps for c in s["candidates"]
                                       if c.get("cvar_admitted") and not c.get("pds_admitted")),
        "verdict_disagreements": disagreements,
        "steps_inside_mdn_region": summary.get("inside_mdn_region_steps"),
        "steps": len(steps),
    }


def arm_metrics(arm: str, record: Dict[str, Any], mode: str, cache: EpisodeCache,
                settings: Dict[str, Any]) -> Dict[str, Any]:
    steps = record["steps"]
    bands = settings["safety_weight_bands"]
    fixed_weights = settings["fixed_signal"]["weights"]
    results = Counter(s["result"] for s in steps)
    out: Dict[str, Any] = {
        "steps": len(steps),
        # landed, crashed and timeout always; stopped or ended only when they occur.
        "results": {k: results.get(k, 0) for k in RESULTS if k in RESULTS[:3] or results.get(k)},
        "mean_flown_fuel": float(np.mean([s["flown_delta_n"][FUEL] for s in steps])),
        "selections": dict(sorted(Counter(s["selected"] or "-" for s in steps).items())),
        "outcome": outcome(steps),
    }
    if arm not in METAMO_ARMS:
        out["selection"] = {"regret": regret(steps, cache, fixed_weights)}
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
    selections_per_band: Dict[str, Counter] = {}
    for s in steps:
        band = band_of(s["signal"]["weights"][SAFETY], bands)
        per_band.setdefault(band, Counter())[s["result"]] += 1
        selections_per_band.setdefault(band, Counter())[s["selected"] or "-"] += 1
    out["results_per_safety_band"] = {b: dict(c) for b, c in sorted(per_band.items())}
    eps = [s["signal"]["epsilon"] for s in steps]
    alpha = [s["signal"]["alpha"] for s in steps]
    safety = [s["signal"]["weights"][SAFETY] for s in steps]
    securing = [s["modulators"]["securing"] for s in steps if s.get("modulators")]
    out["ranges"] = {"epsilon": [min(eps), max(eps)], "alpha": [min(alpha), max(alpha)],
                     "safety_weight": [min(safety), max(safety)],
                     "securing": [min(securing), max(securing)] if securing else None}
    out["decisions"] = decisions(arm, record, settings)
    out["selection"] = {
        "per_safety_band": {b: {"results": dict(per_band[b]), "selections": dict(sorted(selections_per_band[b].items()))}
                            for b in sorted(per_band)},
        "score_gap": score_gap(steps) if arm in ARGMAX_ARMS else None,
        "regret": regret(steps, cache, fixed_weights),
    }
    out["prediction"] = prediction(steps)
    out["metamo"] = metamo_dynamics(steps, record["summary"])
    out["mdn_cvar"] = mdn_cvar(arm, steps, record["summary"])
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


def mode_gap(modes: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Each arm on the same seed against held-out starts: what foresight is worth."""
    if not {"same_seed", "held_out"} <= set(modes):
        return None
    out: Dict[str, Any] = {}
    for arm, same in modes["same_seed"]["arms"].items():
        held = modes["held_out"]["arms"].get(arm)
        if held is None:
            continue
        rows = {
            mode: {"landed": m["results"].get("landed", 0),
                   "mean_flown_fuel": m["outcome"]["mean_flown_fuel"],
                   "mean_flown_delta_r": m["outcome"]["mean_flown_delta_r"]}
            for mode, m in (("same_seed", same), ("held_out", held))
        }
        rows["difference"] = {k: rows["held_out"][k] - rows["same_seed"][k] for k in rows["same_seed"]}
        out[arm] = rows
    return out


def setup(info: Dict[str, Any], cache: EpisodeCache) -> Dict[str, Any]:
    """What was run, from what, and where: everything needed to read or reproduce the run."""
    data = cache.data
    evaluation_flights = sum(len(e["records"]) + 1 for e in data["evaluations"].values())
    # execute_candidate flies the baseline and the policy for every entry.
    execution_flights = 2 * sum(len(skills) for skills in data["executions"].values())

    def seed_range(seeds: Sequence[int]) -> Optional[Dict[str, int]]:
        return {"first": min(seeds), "last": max(seeds), "count": len(seeds)} if seeds else None

    return {
        "frozen": info["frozen"],
        "settings": info.get("settings"),
        "settings_sha256": info["settings_sha256"],
        "commit": info["commit"],
        "metamo_commit": info["metamo_commit"],
        "git_status": info.get("git_status"),
        "settings_content": info["settings_content"],
        "candidate_ids": list(data["candidate_ids"]),
        "evaluation_seeds": seed_range(info["evaluation_seeds"]),
        "execution_seeds": seed_range(info["execution_seeds"]),
        "arms": info["arms"],
        "modes": info["modes"],
        "episodes": {"evaluation": evaluation_flights, "execution": execution_flights,
                     "total": evaluation_flights + execution_flights},
        "runtime_seconds": info.get("runtime_seconds"),
        "platform": info.get("platform"),
        # How the run got its episodes: reused or flown again, and where the cache was built.
        # Runs recorded before the cache kept its provenance have only what the cache itself holds.
        "cache": info.get("cache") or {"reused": None, "rebuilt_because": None,
                                        "built_under": cache.built_under, "fingerprint": cache.fingerprint},
    }


def analyse(run_dir: Path) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    settings = info["settings_content"]
    cache = EpisodeCache.load(run_dir / "episodes.json")
    out: Dict[str, Any] = {
        "frozen": info["frozen"], "settings_sha256": info["settings_sha256"], "commit": info["commit"],
        "metamo_commit": info["metamo_commit"], "evaluation_seeds": info["evaluation_seeds"],
        "execution_seeds": info["execution_seeds"], "rules": RULES,
        "statistics_note": {"added_after_the_run": True, "text": STATISTICS_NOTE},
        "setup": setup(info, cache), "modes": {},
    }
    for mode in info["modes"]:
        records = {arm: json.loads((run_dir / mode / f"{arm}.json").read_text(encoding="utf-8"))
                   for arm in info["arms"]}
        out["modes"][mode] = {
            "arms": {arm: arm_metrics(arm, rec, mode, cache, settings) for arm, rec in records.items()},
            "comparisons": [
                {"kind": kind, "a": a, "b": b, "connected_steps": connected_steps(a, b),
                 "exploratory": connected_steps(a, b),
                 **compare(records[a]["steps"], records[b]["steps"])}
                for kind, a, b in comparisons(settings, info["arms"])
            ],
        }
    out["mode_gap"] = mode_gap(out["modes"])
    return out


# --- Markdown ------------------------------------------------------------------------

def _p(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:.3g}"


def _n(value: Optional[float], spec: str = "+.1f") -> str:
    return "—" if value is None else format(value, spec)


def _count(value: Optional[int], steps: Optional[int] = None) -> str:
    if value is None:
        return "—"
    return f"{value}/{steps}" if steps is not None else str(value)


def _r(values: Optional[Sequence[float]], spec: str = ".3f") -> str:
    return "—" if values is None else f"{format(values[0], spec)}–{format(values[1], spec)}"


def _cell(value: Any) -> str:
    return json.dumps(value).replace("|", "\\|")


def _setup_lines(s: Dict[str, Any]) -> List[str]:
    lines = ["## Setup", "", "| Setting | Value |", "|---|---|"]
    lines += [f"| {k} | `{_cell(v)}` |" for k, v in s["settings_content"].items()]
    platform = s.get("platform")
    platform_text = ("not recorded" if not platform
                     else ", ".join(f"{k} {v}" for k, v in platform.items()))
    status = s.get("git_status") or []
    cache = s.get("cache") or {}
    built = cache.get("built_under")
    if cache.get("reused") is True:
        how = "reused a saved cache whose candidates, seeds and flight fingerprint matched"
    elif cache.get("reused") is False:
        how = "flown for this run (" + "; ".join(cache.get("rebuilt_because") or []) + ")"
    else:
        how = "not recorded"
    tree = built.get("git_status") if built else None
    tree_text = ("tree state unknown" if not isinstance(tree, list)
                 else "clean tree" if not tree
                 else f"{len(tree)} untracked or changed path{'' if len(tree) == 1 else 's'} in the tree")
    where = ("not recorded" if not built
             else f"commit `{str(built.get('commit'))[:10]}`, {tree_text}")
    lines += [
        "",
        f"- candidates ({len(s['candidate_ids'])}): {', '.join(s['candidate_ids'])}",
        f"- arms: {', '.join(s['arms'])}; modes: {', '.join(s['modes'])}",
        f"- episodes in the cache: {s['episodes']['evaluation']} evaluation flights, "
        f"{s['episodes']['execution']} execution flights, {s['episodes']['total']} in all; "
        f"runtime {_n(s.get('runtime_seconds'), '.1f')} s",
        f"- platform: {platform_text}",
        ("- episodes: how this run got its cache, and where the cache was built, were not recorded"
         if how == where == "not recorded" else f"- episodes: {how}; the cache was built under {where}"),
        f"- git status at the run: {'clean' if not status else '; '.join(status)}",
        "",
    ]
    return lines


def _headline_lines(data: Dict[str, Any]) -> List[str]:
    primary = data["comparisons"][0]
    qualifier = " (exploratory)" if primary.get("exploratory") else ""
    lines = ["### Headline", "",
             f"- **Primary ({primary['a']} − {primary['b']}){qualifier}:** landed {primary['landed']['verdict']}; "
             f"flown fuel {primary['flown_fuel']['verdict']}; "
             f"{primary['seeds_flying_different_skills']}/{primary['seeds']} seeds flew different skills."]
    for arm, m in data["arms"].items():
        if arm not in ARGMAX_ARMS:
            continue
        d, n = m["decisions"], m["steps"]
        eps = d["epsilon"]
        eps_picks = "—" if eps is None else _count(eps["picks_changed"], n)
        eps_admissions = "—" if eps is None else "+{}/−{}".format(eps["admissions_gained"], eps["admissions_lost"])
        lines.append(
            f"- **{arm}:** picks changed by the weights {_count(d['picks_changed_by_weights'], n)}; "
            f"by ε {eps_picks} (admissions {eps_admissions}); "
            f"by certification {_count(d['picks_changed_by_certification'], n)}; "
            f"candidates rejected by the guard {d['rejections']['task_failure_guard']}.")
    lines += ["", "\"—\": 0 by construction in that arm (its weights or budget are fixed, or it admits everything).",
              ""]
    return lines


def _mode_lines(mode: str, data: Dict[str, Any]) -> List[str]:
    arms = data["arms"]
    metamo = {a: m for a, m in arms.items() if a in METAMO_ARMS}
    lines = [f"## {mode.replace('_', ' ')}", ""]
    lines += _headline_lines(data)

    lines += ["### Outcomes", "",
              "| Arm | Landed | Crashed | Timeout | Mean flown ΔFuel | Abstained | Admitted / scored | CDS / PDS-only | Selections |",
              "|---|---|---|---|---|---|---|---|---|"]
    for arm, m in arms.items():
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
    lines += ["", "| Arm | Mean flown Δr | Mean flown ΔSafety | Mean flown ΔFuel | Mean episode length |",
              "|---|---|---|---|---|"]
    for arm, m in arms.items():
        o = m["outcome"]
        lines.append(f"| {arm} | {o['mean_flown_delta_r']:+.1f} | {o['mean_flown_safety']:+.1f} | "
                     f"{o['mean_flown_fuel']:+.1f} | {o['mean_flown_steps']:.1f} |")

    lines += ["", "### What changed decisions", "",
              "Against the fixed starting weights and ε; \"—\" where the count is 0 by construction.", "",
              "| Arm | Picks changed by weights | ε-sensitive steps | Admissions gained / lost by ε | "
              "Picks changed by ε | Picks changed by certification | Rejected: guard / PDS | "
              "ε = 0 | ε at max | α at floor | α at max |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, m in metamo.items():
        d, n = m["decisions"], m["steps"]
        eps, bounds = d["epsilon"], d["budget_bounds"]
        lines.append(
            f"| {arm} | {_count(d['picks_changed_by_weights'], n)} | "
            f"{'—' if eps is None else _count(eps['eps_sensitive_steps'], n)} | "
            f"{'—' if eps is None else '+' + str(eps['admissions_gained']) + ' / −' + str(eps['admissions_lost'])} | "
            f"{'—' if eps is None else _count(eps['picks_changed'], n)} | "
            f"{_count(d['picks_changed_by_certification'], n)} | "
            f"{d['rejections']['task_failure_guard']} / {d['rejections']['pds']} | "
            f"{bounds['epsilon_zero']} | {bounds['epsilon_max']} | {bounds['alpha_floor']} | {bounds['alpha_max']} |")
    if "no_certification" in metamo:
        flew = metamo["no_certification"]["decisions"]["flew_a_skill_the_gates_rejected"]
        lines += ["", f"no_certification flew a skill the gates rejected on "
                      f"{flew}/{metamo['no_certification']['steps']} steps."]

    lines += ["", "### Selection quality", "",
              "| Arm | Score gap min / median / max | Steps with ≥ 2 admitted / 1 | Regret mean / max | "
              "Steps with regret > 0 | Steps with regret < 0 | Regret weights |",
              "|---|---|---|---|---|---|---|"]
    for arm, m in arms.items():
        sel = m["selection"]
        gap = sel.get("score_gap")
        reg = sel["regret"]
        gap_text = ("—" if gap is None or gap["min"] is None
                    else f"{gap['min']:.1f} / {gap['median']:.1f} / {gap['max']:.1f}")
        counts = "—" if gap is None else f"{gap['steps_with_two_or_more']} / {gap['steps_with_one']}"
        lines.append(f"| {arm} | {gap_text} | {counts} | {reg['mean']:.1f} / {reg['max']:.1f} | "
                     f"{reg['steps_with_regret']} | {reg['steps_below_zero']} | {reg['weights']} |")
    lines += ["", "| Arm | Safety-weight band | Results | Selections |", "|---|---|---|---|"]
    for arm, m in metamo.items():
        for band, entry in m["selection"]["per_safety_band"].items():
            results = ", ".join(f"{k} {v}" for k, v in entry["results"].items())
            selections = ", ".join(f"{k} {v}" for k, v in entry["selections"].items())
            lines.append(f"| {arm} | {band} | {results} | {selections} |")

    lines += ["", "### Certificates as predictions", "",
              "The selected skill's certified outcome against the flown one"
              + (" (on the same seed the two are one episode, so every error must be 0)." if mode == "same_seed"
                 else ", flown from a start the gates never saw."), "",
              "| Arm | Selected steps | Mean abs error Δr / ΔSafety / ΔFuel | Max abs error Δr / ΔSafety / ΔFuel | "
              "Certified landing, flown not | Certified no landing, flown landed |",
              "|---|---|---|---|---|---|"]
    for arm, m in metamo.items():
        p = m["prediction"]
        mean, top = p["mean_abs_error"], p["max_abs_error"]
        lines.append(
            f"| {arm} | {p['selected_steps']} | "
            f"{_n(mean['delta_r'], '.1f')} / {_n(mean['safety'], '.1f')} / {_n(mean['fuel'], '.1f')} | "
            f"{_n(top['delta_r'], '.1f')} / {_n(top['safety'], '.1f')} / {_n(top['fuel'], '.1f')} | "
            f"{p['certified_landing_flown_not']} | {p['certified_no_landing_flown_landed']} |")
    reuse_rows = [(arm, m["reuse"]) for arm, m in arms.items() if "reuse" in m]
    if reuse_rows:
        lines += ["", "| Arm | Selected skills that landed on the held-out start | Admissions the gate also admits there | "
                      "Rejections the gate would admit there |", "|---|---|---|---|"]
        for arm, ru in reuse_rows:
            lines.append(f"| {arm} | {ru['selected_that_landed']}/{ru['selected_steps']} | "
                         f"{ru['admissions_the_gate_also_admits_on_the_held_out_start']}/{ru['admissions']} | "
                         f"{ru['rejections_the_gate_would_admit_on_the_held_out_start']}/{ru['rejections']} |")
        lines += ["", "| Arm | Skill | Admitted | Still admitted there | Rejected | Admitted there after rejection | "
                      "Selected | Selected and landed there |", "|---|---|---|---|---|---|---|---|"]
        for arm, ru in reuse_rows:
            for skill, e in ru["per_skill"].items():
                lines.append(f"| {arm} | {skill} | {e['admitted']} | {e['still_admitted']} | {e['rejected']} | "
                             f"{e['admitted_there_after_rejection']} | {e['selected']} | {e['selected_landed']} |")

    lines += ["", "### MetaMo dynamics", "",
              "| Arm | Risk min / mean / max | Novelty | Conduciveness | Effort | Fed back not admitted | "
              "Securing | Threshold | Approach | Securing ≥ 0.95 from step |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, m in metamo.items():
        dyn = m["metamo"]
        fb, mods = dyn["feedback"], dyn["modulators"]

        def triple(name: str) -> str:
            s = fb[name] if fb else None
            return "—" if s is None else f"{s['min']:.3f} / {s['mean']:.3f} / {s['max']:.3f}"

        lines.append(
            f"| {arm} | {triple('risk')} | {triple('novelty')} | {triple('conduciveness')} | {triple('effort')} | "
            f"{'—' if fb is None else fb['steps_fed_back_not_admitted']} | "
            f"{_r(mods['securing'] if mods else None)} | {_r(mods['threshold'] if mods else None)} | "
            f"{_r(mods['approach'] if mods else None)} | {_count(dyn['securing_saturated_at_step'])} |")

    side = [(arm, m["mdn_cvar"]) for arm, m in metamo.items() if m.get("mdn_cvar")]
    lines += ["", "### MDN and CVaR side report", ""]
    if side:
        lines += ["Reported beside the decision; only the configured gates decide.", "",
                  "| Arm | Admitted: PDS / CVaR / OR / AND | CVaR admits, PDS rejects | Verdict disagreements | "
                  "Steps with the weights inside the MDN region |", "|---|---|---|---|---|"]
        for arm, mc in side:
            totals = mc["gate_admitted_totals"] or {}
            lines.append(
                f"| {arm} | {totals.get('pds', '—')} / {totals.get('cvar', '—')} / {totals.get('pds_or_cvar', '—')} / "
                f"{totals.get('pds_and_cvar', '—')} | {mc['cvar_admits_pds_rejects']} | "
                f"{mc['verdict_disagreements']} | {_count(mc['steps_inside_mdn_region'], mc['steps'])} |")
    else:
        lines.append("Not recorded: the run had no MDN and no CVaR gate.")

    exploratory = any(c.get("exploratory") for c in data["comparisons"])
    lines += ["", "### Paired comparisons", ""]
    if exploratory:
        which = ("Every comparison below involves" if all(c.get("exploratory") for c in data["comparisons"])
                 else "The comparisons marked exploratory involve")
        lines += [f"{which} an arm whose steps form one connected sequence, so its interval and p-value "
                  "are exploratory (see the statistics note at the top).", ""]
    lines += ["| Comparison | Kind | Seeds flying different skills | Landed: mean diff [95 % CI], p | "
              "Flown ΔFuel: mean diff [95 % CI], p | "
              + ("Verdict, exploratory (landed / fuel)" if exploratory else "Verdict (landed / fuel)") + " |",
              "|---|---|---|---|---|---|"]
    for c in data["comparisons"]:
        ld, fu = c["landed"], c["flown_fuel"]
        lines.append(
            f"| {c['a']} − {c['b']} | {c['kind']} | {c['seeds_flying_different_skills']}/{c['seeds']} | "
            f"{ld['mean_difference']:+.3f} [{ld['interval_95'][0]:+.3f}, {ld['interval_95'][1]:+.3f}], {_p(ld['sign_test_p'])} | "
            f"{fu['mean_difference']:+.1f} [{fu['interval_95'][0]:+.1f}, {fu['interval_95'][1]:+.1f}], {_p(fu['sign_test_p'])} | "
            f"{ld['verdict']} / {fu['verdict']} |")
    lines += ["", "Descriptive only, no verdict:", "",
              "| Comparison | Kind | Flown Δr: mean diff [95 % CI], p | Flown ΔSafety: mean diff [95 % CI], p |",
              "|---|---|---|---|"]
    for c in data["comparisons"]:
        desc = c.get("descriptive")
        if not desc:
            continue
        dr, sa = desc["flown_delta_r"], desc["flown_safety"]
        lines.append(
            f"| {c['a']} − {c['b']} | {c['kind']} | "
            f"{dr['mean_difference']:+.1f} [{dr['interval_95'][0]:+.1f}, {dr['interval_95'][1]:+.1f}], {_p(dr['sign_test_p'])} | "
            f"{sa['mean_difference']:+.1f} [{sa['interval_95'][0]:+.1f}, {sa['interval_95'][1]:+.1f}], {_p(sa['sign_test_p'])} |")
    lines += ["", "Seeds where the two arms flew different skills:", ""]
    for c in data["comparisons"]:
        seeds = c["differing_seeds"]
        detail = "none" if not seeds else "; ".join(
            f"{d['seed']}: {d['a']} {d['a_result']} / {d['b']} {d['b_result']}, ΔFuel {d['fuel_difference']:+.1f}"
            for d in seeds)
        lines.append(f"- {c['a']} − {c['b']}: {detail}")
    lines.append("")
    return lines


def _mode_gap_lines(gap: Optional[Dict[str, Any]]) -> List[str]:
    if not gap:
        return []
    lines = ["## Same seed against held out", "",
             "Each arm certified on the same seeds; held-out flies the selection from a start the gates never saw.", "",
             "| Arm | Landed: same seed / held out | Mean flown ΔFuel: same seed / held out (diff) | "
             "Mean flown Δr: same seed / held out (diff) |", "|---|---|---|---|"]
    for arm, rows in gap.items():
        same, held, diff = rows["same_seed"], rows["held_out"], rows["difference"]
        lines.append(
            f"| {arm} | {same['landed']} / {held['landed']} | "
            f"{same['mean_flown_fuel']:+.1f} / {held['mean_flown_fuel']:+.1f} ({diff['mean_flown_fuel']:+.1f}) | "
            f"{same['mean_flown_delta_r']:+.1f} / {held['mean_flown_delta_r']:+.1f} ({diff['mean_flown_delta_r']:+.1f}) |")
    return lines + [""]


def markdown(summary: Dict[str, Any]) -> str:
    seeds, execution = summary["evaluation_seeds"], summary["execution_seeds"]
    lines = [
        "# LunarLander evaluation summary", "",
        f"- frozen settings: **{summary['frozen']}** (sha256 `{summary['settings_sha256'][:16]}`), "
        f"commit `{summary['commit'][:10]}`, MetaMo `{summary['metamo_commit']}`",
        f"- evaluation seeds {seeds[0]}–{seeds[-1]} ({len(seeds)}); held-out starts "
        f"{execution[0]}–{execution[-1]}", "",
        f"**Rule:** {summary['rules']}", "",
        f"**Statistics (added after the run):** {summary['statistics_note']['text']}", "",
    ]
    lines += _setup_lines(summary["setup"])
    for mode, data in summary["modes"].items():
        lines += _mode_lines(mode, data)
    lines += _mode_gap_lines(summary.get("mode_gap"))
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
