"""Count the landing once or twice: the comparison under the task-danger risk.

Two scoring conventions on MO-LunarLander:

  kept  the landing result counts in both delta_r and delta_n Safety (the
        convention in use, env/lunar_lander_wrapper.py)
  once  Safety is the shaping only. With gamma = 1, delta_r is the summed
        terminal reward, so the "once" Safety delta is delta_S - delta_r on
        the same records and the same flown outcomes. No second set of
        episodes is needed, and no repository code changes.

Each convention uses its own eps unit: U = s_r + s_n over the task set on
seeds 1-20 (the calibration the LunarLander unit 300.9 comes from).

Parts:
  offline   on the stored records (seeds 1-40): admissions per eps, eps
            sensitivity, selections at the Safety weights MetaMo visits,
            switch weights (experiments/priorities/switch_weights.py) and the
            gate verdicts with the untrained and the trained MDN
            (experiments/mdn_cvar/compare_gates.py), each with the
            convention's unit
  governor  the real MetaMo governor fed median crash, timeout and landing
            outcomes, with the task danger episode_outcome(..., task_risk=True)
            sets, in sustained and mixed sequences
  live      the demo itself, seeds 1-16, --epsilon-scale on --risk task, on
            the ppo, tradeoff (with the trained MDN) and ci candidates. "kept"
            is the demo unchanged; "once" wraps the three functions the demo
            calls (evaluate_candidates, execute_candidate,
            lunar_lander_epsilon_scale) for the length of that run only.

Needs runs/epsilon_scale/records.json (experiments/epsilon_scale/collect.py),
the tracked models/pilot_ppo.pt and models/lunar_mdn.pth, and a MetaMo
checkout. Development seeds only; anything else is refused. Writes
runs/count_once/recheck.json (untracked).

    python experiments/epsilon_scale/collect.py
    python experiments/count_once/recheck.py
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import demo.run_lunar_lander_metamo as lunar_demo  # noqa: E402
import experiments.mdn_cvar.compare_gates as compare_gates  # noqa: E402
import experiments.priorities.switch_weights as switch_weights  # noqa: E402
from bridge.epsilon_scale import EpsilonScale  # noqa: E402
from bridge.protocol import SkillOutcome  # noqa: E402
from env.lunar_lander_metamo import (  # noqa: E402
    LUNAR_LANDER_EPSILON_UNIT,
    LUNAR_LANDER_PAYOFF_FLOOR,
    make_lunar_lander_governor,
)
from env.lunar_lander_rollout import (  # noqa: E402
    APPRAISAL_SCALE_FLOOR,
    EPISODE_STEP_LIMIT,
    TASK_RISK_CRASH,
    TASK_RISK_LANDING,
    TASK_RISK_TIMEOUT,
)
from env.lunar_lander_wrapper import SubRepEnv  # noqa: E402

RECORDS = REPO / "runs" / "epsilon_scale" / "records.json"
OUT = REPO / "runs" / "count_once" / "recheck.json"
LIVE_DIR = REPO / "runs" / "count_once"
TRAINED = REPO / "models" / "lunar_mdn.pth"

CONVENTIONS = ("kept", "once")
ALLOWED_SEEDS = range(1, 41)
POOL = ("task", "tradeoff")  # the demo's `tradeoff` candidates
EPS_GRID = (0.0, 0.1, 0.2, 0.37, 0.5)
# MetaMo's starting Safety weight, the task risk's resting level, the motive risk's peak.
SAFETY_WEIGHTS = (0.632, 0.26, 0.75)
# The live ranges measured on seeds 1-16 (the mapping's reach at the initial goals, and visited).
REACHABLE, VISITED = (0.250, 0.899), (0.26, 0.75)
TASK_RISK = {"landed": TASK_RISK_LANDING, "crashed": TASK_RISK_CRASH, "timeout": TASK_RISK_TIMEOUT}
SEQUENCES = {
    "30 landings": ["landed"] * 30,
    "30 crashes": ["crashed"] * 30,
    "30 timeouts": ["timeout"] * 30,
    "8 crashes then 16 landings": ["crashed"] * 8 + ["landed"] * 16,
    "8 landings then 16 crashes": ["landed"] * 8 + ["crashed"] * 16,
}
LIVE_RUNS = {
    "ppo": ["--candidates", "ppo"],
    "tradeoff": ["--candidates", "tradeoff", "--mdn", str(TRAINED)],
    "ci": ["--candidates", "ci"],
}
LIVE_BASE = ["--steps", "16", "--seed", "1", "--epsilon-scale", "on", "--risk", "task"]


# --- the two conventions -----------------------------------------------------

def convert(delta_r: float, delta_n: Sequence[float], convention: str) -> List[float]:
    """delta_n under `convention`: "once" removes the landing result from Safety."""
    out = [float(v) for v in delta_n]
    if convention == "once":
        out[0] -= float(delta_r)
    return out


def convert_row(row: Dict[str, Any], convention: str) -> Dict[str, Any]:
    return {**row, "delta_n": convert(row["delta_r"], row["delta_n"], convention)}


def unit_for(rows: Sequence[Dict[str, Any]], convention: str) -> float:
    """U = s_r + s_n over the task set on seeds 1-20, floored like the appraisal scales."""
    calib = [convert_row(r, convention) for r in rows if r["set"] == "task" and 1 <= r["seed"] <= 20]
    s_r = max(float(np.mean([abs(r["delta_r"]) for r in calib])), APPRAISAL_SCALE_FLOOR)
    s_n = max(float(np.mean([np.mean(np.abs(r["delta_n"])) for r in calib])), APPRAISAL_SCALE_FLOOR)
    return s_r + s_n


def admits(row: Dict[str, Any], epsilon: float, unit: float) -> bool:
    """The guarded fixed-unit PDS rule (bridge/epsilon_scale.py) on a stored row."""
    if row["baseline_payoff"] + row["delta_r"] < LUNAR_LANDER_PAYOFF_FLOOR:
        return False
    return row["delta_r"] + min(row["delta_n"]) >= -epsilon * unit


def rule_for(unit: float):
    return lambda row, epsilon: admits(row, epsilon, unit)


def kind(row: Dict[str, Any]) -> str:
    if row["landed"]:
        return "fuel-wasting landing" if row["set"] == "tradeoff" else "landing"
    return "crash" if row["crashed"] else "timeout"


def pick(rows: Sequence[Dict[str, Any]], safety: float) -> Optional[Dict[str, Any]]:
    """The selector's choice: highest delta_r + w . delta_n, ties to the lower skill_id."""
    if not rows:
        return None
    w = np.array([safety, 1.0 - safety])
    return min(rows, key=lambda r: (-(r["delta_r"] + float(w @ np.asarray(r["delta_n"]))), r["skill_id"]))


# --- offline -----------------------------------------------------------------

def offline(all_rows: List[Dict[str, Any]], units: Dict[str, float]) -> Dict[str, Any]:
    raw = [r for r in all_rows if r["set"] in POOL]
    seeds = sorted({r["seed"] for r in raw})
    rows = {c: [convert_row(r, c) for r in raw] for c in CONVENTIONS}
    by_key = {(r["seed"], r["skill_id"]): r for r in raw}
    result: Dict[str, Any] = {"records": len(raw), "admitted": {}, "admission_differences": {},
                              "eps_sensitivity": {}, "selections": {}, "switch_weights": {}, "gates": {}}

    admitted = {}
    for c in CONVENTIONS:
        for eps in EPS_GRID:
            chosen = [r for r in rows[c] if admits(r, eps, units[c])]
            admitted[(c, eps)] = {(r["seed"], r["skill_id"]) for r in chosen}
            result["admitted"][f"{c} eps={eps}"] = dict(Counter(kind(r) for r in chosen), total=len(chosen))
    for eps in EPS_GRID:
        result["admission_differences"][str(eps)] = {
            "only_kept": dict(Counter(kind(by_key[k]) for k in admitted[("kept", eps)] - admitted[("once", eps)])),
            "only_once": dict(Counter(kind(by_key[k]) for k in admitted[("once", eps)] - admitted[("kept", eps)])),
        }
    for c in CONVENTIONS:
        flips = sum(1 for r in rows[c] if admits(r, 0.0, units[c]) != admits(r, 0.5, units[c]))
        sensitive = sum(
            1 for s in seeds
            if sum(admits(r, 0.0, units[c]) for r in rows[c] if r["seed"] == s)
            != sum(admits(r, 0.5, units[c]) for r in rows[c] if r["seed"] == s)
        )
        result["eps_sensitivity"][c] = {"records_changing_between_eps_0_and_0.5": flips,
                                        "seeds_with_an_eps_sensitive_admission": sensitive}

    for eps in (0.1, 0.37):
        for safety in SAFETY_WEIGHTS:
            differ, lands = [], Counter()
            for seed in seeds:
                ids = {}
                for c in CONVENTIONS:
                    p = pick([r for r in rows[c] if r["seed"] == seed and admits(r, eps, units[c])], safety)
                    ids[c] = p["skill_id"] if p else None
                    lands[c] += bool(p and p["landed"])
                if ids["kept"] != ids["once"]:
                    differ.append([seed, ids["kept"], ids["once"]])
            result["selections"][f"eps={eps} safety={safety}"] = {"seeds_where_the_pick_differs": differ,
                                                                    "picks_that_land": dict(lands)}

    # The switch-weight and gate scripts read their PDS rule from a module-level
    # name; point it at this convention's unit for the call.
    for c in CONVENTIONS:
        switch_weights.admitted = rule_for(units[c])
        analysed = switch_weights.analyse(rows[c], seeds)
        for pool, per_seed in analysed["pools"].items():
            points = [w["s"] for d in per_seed.values() for w in d["switches"]]
            result["switch_weights"][f"{c} {pool}"] = {
                "seeds_with_a_switch": sum(1 for d in per_seed.values() if d["switches"]),
                "switch_points": len(points),
                "reachable": sum(1 for p in points if REACHABLE[0] <= p <= REACHABLE[1]),
                "inside_the_visited_range": sum(1 for p in points if VISITED[0] <= p <= VISITED[1]),
            }

    env = SubRepEnv(seed=seeds[0])
    try:
        starts = {s: np.asarray(env.reset(seed=s)[0], dtype=np.float32) for s in seeds}
    finally:
        env.close()
    for c in CONVENTIONS:
        compare_gates.pds_admits = rule_for(units[c])
        with contextlib.redirect_stdout(io.StringIO()):
            gates = compare_gates.offline(rows[c], starts)
        for config, value in gates.items():
            result["gates"][f"{c} {config}"] = {
                "admitted": {g: sum(n.values()) for g, n in value["admitted"].items()},
                "pds_rejections_overturned_by_cvar": value["pds_rejections_overturned_by_cvar"],
            }
    return result


# --- the governor ------------------------------------------------------------

def governor(all_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    raw = [r for r in all_rows if r["set"] in POOL]
    result: Dict[str, Any] = {}
    for c in CONVENTIONS:
        rows = [convert_row(r, c) for r in raw]
        first = [r for r in rows if r["seed"] == 1]  # the demo's appraisal scales: the first seed
        payoff_scale = max(float(np.mean([abs(r["delta_r"]) for r in first])) or 1.0, APPRAISAL_SCALE_FLOOR)
        motive_scale = max(float(np.mean([np.mean(np.abs(r["delta_n"])) for r in first])) or 1.0,
                           APPRAISAL_SCALE_FLOOR)
        calib = [r for r in rows if 1 <= r["seed"] <= 20]
        outcomes = {}
        for k in TASK_RISK:
            group = [r for r in calib if (k == "landed" and r["landed"]) or (k == "crashed" and r["crashed"])
                     or (k == "timeout" and not r["landed"] and not r["crashed"])]
            outcomes[k] = SkillOutcome(
                delta_r=float(np.median([r["delta_r"] for r in group])),
                delta_n=np.median([r["delta_n"] for r in group], axis=0),
                admitted=True,
                effort=min(float(np.median([r["steps"] for r in group])) / EPISODE_STEP_LIMIT, 1.0),
                risk=TASK_RISK[k],
            )
        result[c] = {"appraisal_scales": [payoff_scale, motive_scale]}
        for name, sequence in SEQUENCES.items():
            gov = make_lunar_lander_governor(payoff_scale=payoff_scale, motive_scale=motive_scale)
            trace = []
            for k in sequence:
                gov.step(outcomes[k])
                signal = gov.signal()
                trace.append((gov.modulator_summary()["securing"], float(signal.pds_epsilon),
                              float(signal.weights[0])))
            t = np.array(trace)
            entry = {"securing_max": float(t[:, 0].max()), "securing_end": float(t[-1, 0]),
                     "eps_min": float(t[:, 1].min()), "eps_end": float(t[-1, 1]),
                     "eps_zero_steps": int((t[:, 1] == 0).sum()), "safety_weight_end": float(t[-1, 2])}
            if name.startswith("8 crashes"):
                back = [i - 7 for i in range(8, len(t)) if t[i, 1] >= 0.1]
                entry["landings_until_eps_reaches_0.1"] = back[0] if back else None
            result[c][name] = entry
    return result


# --- live --------------------------------------------------------------------

@contextlib.contextmanager
def counted_once(unit: float):
    """Run the demo with Safety counted once and the given eps unit; restored on exit."""
    original = (lunar_demo.evaluate_candidates, lunar_demo.execute_candidate,
                lunar_demo.lunar_lander_epsilon_scale)
    evaluate, execute, _ = original

    def evaluate_once(*args, **kwargs):
        baseline, records = evaluate(*args, **kwargs)
        return baseline, [dataclasses.replace(r, delta_n=tuple(convert(r.delta_r, r.delta_n, "once")))
                          for r in records]

    def execute_once(*args, **kwargs):
        delta_r, delta_n, info = execute(*args, **kwargs)
        return delta_r, convert(delta_r, delta_n, "once"), info

    lunar_demo.evaluate_candidates = evaluate_once
    lunar_demo.execute_candidate = execute_once
    lunar_demo.lunar_lander_epsilon_scale = lambda: EpsilonScale(
        unit=unit, payoff_floor=LUNAR_LANDER_PAYOFF_FLOOR
    )
    try:
        yield
    finally:
        (lunar_demo.evaluate_candidates, lunar_demo.execute_candidate,
         lunar_demo.lunar_lander_epsilon_scale) = original


def live(units: Dict[str, float]) -> Dict[str, Any]:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Any] = {}
    for name, extra in LIVE_RUNS.items():
        picks = {}
        for c in CONVENTIONS:
            path = LIVE_DIR / f"live_{name}_{c}.json"
            # The direct mapping, as this re-check measured it.
            argv = ["--mode", "direct"] + LIVE_BASE + extra + ["--json-out", str(path)]
            with contextlib.redirect_stdout(io.StringIO()):
                with (counted_once(units[c]) if c == "once" else contextlib.nullcontext()):
                    code = lunar_demo.main(argv)
            if code != 0:
                raise RuntimeError(f"demo run {name} ({c}) failed")
            data = json.loads(path.read_text(encoding="utf-8"))
            steps, summary = data["steps"], data["summary"]
            eps = [s["signal"]["epsilon"] for s in steps]
            securing = [s["modulators"]["securing"] for s in steps]
            entry = {
                "eps_unit": data["config"]["epsilon_scale"]["unit"],
                "appraisal_scales": [data["config"]["payoff_scale"], data["config"]["motive_scale"]],
                "eps_range": [min(eps), max(eps)],
                "eps_zero_steps": sum(1 for e in eps if e == 0.0),
                "eps_sensitive_steps": summary["eps_sensitive_steps"],
                "securing_range": [min(securing), max(securing)],
                "admitted_total": summary["admitted_total"],
                "selections": summary["selections"],
                "results": summary["results"],
            }
            if "gate_admitted_totals" in summary:
                entry["gate_admitted_totals"] = summary["gate_admitted_totals"]
                entry["inside_mdn_region_steps"] = sum(1 for s in steps if s["w_t_inside_mdn_region"])
            result[f"{name} {c}"] = entry
            picks[c] = [s["selected"] for s in steps]
        result[f"{name}: steps where the pick differs"] = [
            i for i, (a, b) in enumerate(zip(picks["kept"], picks["once"])) if a != b
        ]
    return result


def main() -> int:
    if not RECORDS.is_file():
        print(f"error: run experiments/epsilon_scale/collect.py first ({RECORDS})", file=sys.stderr)
        return 2
    rows = json.loads(RECORDS.read_text(encoding="utf-8"))
    outside = sorted({r["seed"] for r in rows if r["seed"] not in ALLOWED_SEEDS})
    if outside:
        print(f"error: records hold seeds outside {ALLOWED_SEEDS.start}-{ALLOWED_SEEDS.stop - 1}: {outside[:5]}",
              file=sys.stderr)
        return 2
    units = {c: unit_for(rows, c) for c in CONVENTIONS}
    if abs(units["kept"] - LUNAR_LANDER_EPSILON_UNIT) > 0.05:
        print(f"error: the kept unit {units['kept']:.2f} does not reproduce {LUNAR_LANDER_EPSILON_UNIT}",
              file=sys.stderr)
        return 2
    report = {"eps_units": units, "offline": offline(rows, units), "governor": governor(rows),
              "live": live(units)}
    print(json.dumps(report, indent=1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"saved: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
