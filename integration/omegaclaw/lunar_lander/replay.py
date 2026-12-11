"""Explanation requests from the recorded decisions of a LunarLander evaluation run.

The evaluation writes every step of every arm to `<run>/<mode>/<arm>.json`
(experiments/lunar_lander_adaptive/run_evaluation.py). Replaying those steps
asks OmegaClaw to explain decisions SubRep already made, with no new flights.

Only the arms that select by score are replayed. `random_certified` picks an
admitted skill at random and `no_certification` treats every candidate as
admitted, so neither decision is the best score among the admitted skills that
the contract checks against.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from ..contracts import RecommendationOutcome, RecommendationRequest
from .requests import (
    LUNAR_LANDER_OBJECTIVES,
    build_request,
    candidates_from_step,
    task_context,
)

REPLAY_ARMS = (
    "adaptive",
    "fixed",
    "adaptive_weights_fixed_budgets",
    "fixed_weights_adaptive_budgets",
)
MODES = ("same_seed", "held_out")


@dataclass(frozen=True)
class ReplayItem:
    """One recorded decision and its request."""

    arm: str
    mode: str
    step: int
    decision_seed: int
    flight_seed: int
    selected: Optional[str]
    cvar_tail_level: float
    request: RecommendationRequest


def load_arm(run_dir: str | Path, mode: str, arm: str) -> dict[str, Any]:
    """The recorded steps of one arm in one mode."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    path = Path(run_dir) / mode / f"{arm}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def replay_requests(
    arm_record: Mapping[str, Any],
    *,
    objective_ids: Sequence[str] = LUNAR_LANDER_OBJECTIVES,
    seeds: Optional[Iterable[int]] = None,
) -> list[ReplayItem]:
    """One request per recorded step, optionally only for the given decision seeds.

    Raises:
        ValueError: the arm does not select by score, a step has no PDS
            tolerance (a run without the epsilon scale), or a requested seed
            is not in the record.
        DecisionMismatch: a request's decision differs from the recorded pick.
    """
    arm = arm_record["arm"]
    mode = arm_record["mode"]
    if arm not in REPLAY_ARMS:
        raise ValueError(
            f"arm {arm!r} does not select the best-scoring admitted skill; "
            f"only {REPLAY_ARMS} can be replayed"
        )
    steps = list(arm_record["steps"])
    if seeds is not None:
        wanted = [int(seed) for seed in seeds]
        by_seed = {int(step["seed"]): step for step in steps}
        missing = [seed for seed in wanted if seed not in by_seed]
        if missing:
            raise ValueError(f"decision seeds {missing} are not in the {arm} {mode} record")
        steps = [by_seed[seed] for seed in wanted]

    items = []
    for step in steps:
        if step.get("pds_tolerance") is None:
            raise ValueError(
                f"step {step['step']} has no pds_tolerance: replay needs a run with the epsilon scale"
            )
        decision_seed = int(step["seed"])
        flight_seed = int(step.get("execution_seed", decision_seed))
        signal = step["signal"]
        context = task_context(
            decision_step=step["step"],
            decision_seed=decision_seed,
            flight_seed=flight_seed,
            pds_epsilon=signal["epsilon"],
            pds_tolerance=step["pds_tolerance"],
            modulators=step.get("modulators"),
        )
        request = build_request(
            objective_ids=objective_ids,
            weights=signal["weights"],
            tolerance=step["pds_tolerance"],
            candidates=candidates_from_step(step),
            selected_skill_id=step["selected"],
            task_context=context,
            request_id=f"lunar-{mode}-{arm}-seed{decision_seed}",
        )
        items.append(
            ReplayItem(
                arm=arm,
                mode=mode,
                step=int(step["step"]),
                decision_seed=decision_seed,
                flight_seed=flight_seed,
                selected=step["selected"],
                cvar_tail_level=float(signal["alpha"]),
                request=request,
            )
        )
    return items


def explain(
    items: Sequence[ReplayItem],
    recommend: Callable[[RecommendationRequest], RecommendationOutcome],
) -> list[dict[str, Any]]:
    """Ask for each explanation in turn; one result per item, in the shape `demo.summarize` reads."""
    results = []
    for item in items:
        started = perf_counter()
        outcome = recommend(item.request)
        results.append(
            {
                "scenario": f"{item.arm}/{item.mode}/seed{item.decision_seed}",
                "arm": item.arm,
                "mode": item.mode,
                "step": item.step,
                "decision_seed": item.decision_seed,
                "flight_seed": item.flight_seed,
                "subrep_selected": item.selected,
                "cvar_tail_level": item.cvar_tail_level,
                "evidence_label": item.request.evidence_label,
                "latency_seconds": perf_counter() - started,
                "advisory_concern_codes": advisory_codes(outcome),
                "outcome": outcome.to_dict(),
            }
        )
    return results


def advisory_codes(outcome: RecommendationOutcome) -> list[str]:
    """The codes of the advisory concerns in an accepted reply; recorded, never applied."""
    response = outcome.response or {}
    return [concern["code"] for concern in response.get("advisory_concerns") or ()]
