"""One SubRep decision on MO-LunarLander as one OmegaClaw explanation request.

The MetaMo loop certifies every candidate afresh on each start, so a decision is
a list of candidates with their deltas and verdicts, the weights SubRep scored
them with, and the PDS tolerance the gate used. This module turns that into a
`RecommendationRequest`:

* each admitted candidate becomes `SkillEvidence`, its score recomputed from the
  weights, its gate CDS when delta_r + min(delta_n) >= 0 and PDS otherwise;
* each rejected candidate becomes a `GATE_FAILED` exclusion whose reason names
  the check that rejected it: the task-failure guard or the PDS gate;
* the contract builds its own decision from the admitted scores, and that
  decision must name SubRep's pick, or abstain when SubRep abstained.

Candidates come from two sources: the controller's records during a live run
(`candidates_from_records`) and a recorded evaluation step
(`candidates_from_step`). Both become the same `Candidate` form first, so one
builder serves both.

The objective ids are passed in, so nothing here assumes two objectives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional, Sequence

from bridge.epsilon_scale import TASK_FAILURE

from ..contracts import (
    ObjectiveWeight,
    RecommendationRequest,
    RiskBudget,
    SkillEvidence,
    SkillExclusion,
)

LUNAR_LANDER_OBJECTIVES = ("Safety", "Fuel")
EVIDENCE_LABEL = "OBSERVED"
WEIGHT_REGION = "FULL_SIMPLEX"

# Reasons carry no numbers, so a number in an explanation can only come from the
# evidence, and no apostrophes, which Omega rewrites before its model reads them.
GUARD_REASON = (
    "Its own payoff on this start is below the task floor, so the SubRep task-failure "
    "guard rejected it before the PDS gate."
)
PDS_REASON = (
    "Rejected by the PDS gate: its reward change plus its worst objective change is "
    "below the negative PDS tolerance."
)

# The modulators that set the budgets; the context carries these when the arm has them.
CONTEXT_MODULATORS = ("securing", "threshold", "approach")


class DecisionMismatch(ValueError):
    """The contract's decision does not name the skill SubRep selected."""

    def __init__(self, subrep_pick: Optional[str], contract_pick: Optional[str]) -> None:
        self.subrep_pick = subrep_pick
        self.contract_pick = contract_pick
        super().__init__(
            f"SubRep selected {subrep_pick!r} but the contract ranks {contract_pick!r} first"
            " (None means an abstention)"
        )


@dataclass(frozen=True)
class Candidate:
    """One certified candidate, as both sources describe it."""

    skill_id: str
    delta_r: float
    delta_n: tuple[float, ...]
    admitted: bool
    task_failure: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "delta_r", float(self.delta_r))
        object.__setattr__(self, "delta_n", tuple(float(v) for v in self.delta_n))
        object.__setattr__(self, "admitted", bool(self.admitted))
        object.__setattr__(self, "task_failure", bool(self.task_failure))
        if self.admitted and self.task_failure:
            raise ValueError(f"{self.skill_id!r} cannot be both admitted and a task failure")

    @property
    def raw_margin(self) -> float:
        """delta_r + min(delta_n): the margin over the full weight simplex."""
        return self.delta_r + min(self.delta_n)


def candidates_from_records(records: Iterable[Any]) -> list[Candidate]:
    """The controller's records for one step: its verdicts and task-failure marks."""
    return [
        Candidate(
            skill_id=record.skill_id,
            delta_r=record.delta_r,
            delta_n=tuple(record.delta_n),
            admitted=bool(getattr(record, "is_certified", False)),
            task_failure=(getattr(record, "metadata", None) or {}).get("rejection_reason")
            == TASK_FAILURE,
        )
        for record in records
    ]


def candidates_from_step(step: Mapping[str, Any]) -> list[Candidate]:
    """A recorded evaluation step's candidates."""
    return [
        Candidate(
            skill_id=c["skill_id"],
            delta_r=c["delta_r"],
            delta_n=tuple(c["delta_n"]),
            admitted=c["admitted"],
            task_failure=c.get("task_failure", False),
        )
        for c in step["candidates"]
    ]


def _evidence(
    candidate: Candidate, weights: Mapping[str, float], objective_ids: Sequence[str], tolerance: float
) -> SkillEvidence:
    deltas = dict(zip(objective_ids, candidate.delta_n))
    raw = candidate.raw_margin
    cds = raw >= 0.0
    margin = raw if cds else raw + tolerance
    if margin < 0.0:
        raise ValueError(
            f"{candidate.skill_id!r} is marked admitted but its PDS margin "
            f"{raw!r} is below the negative tolerance {-tolerance!r}"
        )
    # The contract's own formula and order, so its exact check passes.
    score = candidate.delta_r + sum(weights[name] * deltas[name] for name in weights)
    return SkillEvidence(
        skill_id=candidate.skill_id,
        score=float(score),
        delta_r=candidate.delta_r,
        objective_deltas=deltas,
        gate_type="CDS" if cds else "PDS",
        admission_margin=float(margin),
        epsilon=0.0 if cds else float(tolerance),
        weight_region_type=WEIGHT_REGION,
        evidence_label=EVIDENCE_LABEL,
    )


def _exclusion(candidate: Candidate) -> SkillExclusion:
    return SkillExclusion(
        skill_id=candidate.skill_id,
        reason_code="GATE_FAILED",
        reason=GUARD_REASON if candidate.task_failure else PDS_REASON,
        evidence_label=EVIDENCE_LABEL,
    )


def build_request(
    *,
    objective_ids: Sequence[str],
    weights: Sequence[float],
    tolerance: float,
    candidates: Sequence[Candidate],
    selected_skill_id: Optional[str],
    task_context: Mapping[str, Any],
    request_id: str,
    created_at: Optional[str] = None,
) -> RecommendationRequest:
    """One decision as a validated request whose decision is SubRep's own.

    Args:
        objective_ids: the objective names, in the order of `weights` and of
            every candidate's delta_n.
        weights: the weights SubRep scored this decision with.
        tolerance: the PDS tolerance the gate used, in delta units.
        candidates: every candidate of the step, admitted or not.
        selected_skill_id: SubRep's pick; None when it abstained.

    Raises:
        ValueError: lengths disagree, a skill id repeats, or an admitted
            candidate lies outside the tolerance.
        DecisionMismatch: the contract's decision does not name SubRep's pick.
    """
    objective_ids = tuple(objective_ids)
    weights = tuple(float(w) for w in weights)
    if len(objective_ids) != len(weights):
        raise ValueError(
            f"{len(objective_ids)} objective ids but {len(weights)} weights"
        )
    for candidate in candidates:
        if len(candidate.delta_n) != len(objective_ids):
            raise ValueError(
                f"{candidate.skill_id!r} has {len(candidate.delta_n)} objective deltas, "
                f"expected {len(objective_ids)}"
            )
    ids = [candidate.skill_id for candidate in candidates]
    repeated = sorted({skill_id for skill_id in ids if ids.count(skill_id) > 1})
    if repeated:
        raise ValueError(f"skill ids repeat: {repeated}")
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"tolerance must be finite and non-negative, got {tolerance!r}")

    weight_by_id = dict(zip(objective_ids, weights))
    admitted = sorted(
        (_evidence(c, weight_by_id, objective_ids, tolerance) for c in candidates if c.admitted),
        key=lambda skill: skill.skill_id,
    )
    exclusions = sorted(
        (_exclusion(c) for c in candidates if not c.admitted),
        key=lambda exclusion: exclusion.skill_id,
    )
    request = RecommendationRequest(
        request_id=request_id,
        created_at=created_at or datetime.now(timezone.utc).isoformat(),
        task_context=dict(task_context),
        objective_weights=tuple(ObjectiveWeight(i, w) for i, w in zip(objective_ids, weights)),
        risk_budget=RiskBudget(),
        admitted_skills=tuple(admitted),
        exclusions=tuple(exclusions),
        evidence_label=EVIDENCE_LABEL,
    )
    contract_pick = request.subrep_decision.selected_skill_id
    if contract_pick != selected_skill_id:
        raise DecisionMismatch(selected_skill_id, contract_pick)
    return request


def task_context(
    *,
    decision_step: int,
    decision_seed: int,
    flight_seed: int,
    pds_epsilon: float,
    pds_tolerance: float,
    modulators: Optional[Mapping[str, float]] = None,
) -> dict[str, Any]:
    """The few facts about a decision that the evidence does not already hold.

    Kept small on purpose: every number here is one an explanation may quote,
    and one a wrong claim can match by chance. The CVaR tail level is left out
    because only the PDS gate admits in this loop; the run report records it.
    There is no flight result: the explanation is asked for before the flight.

    Args:
        decision_seed: the start the candidates were certified on.
        flight_seed: the start the selected skill flies from: the decision
            seed in same-seed runs, the decision seed plus the run's offset in
            held-out runs.
        pds_epsilon: the epsilon the gate used: MetaMo's in the arms where
            MetaMo sets the budget, the fixed one otherwise.
        modulators: MetaMo's modulators, when the arm has them; omitted
            otherwise.
    """
    context: dict[str, Any] = {
        "environment": "MO-LunarLander",
        "decision_step": int(decision_step),
        "decision_seed": int(decision_seed),
        "flight_seed": int(flight_seed),
        "pds_epsilon": float(pds_epsilon),
        "pds_tolerance": float(pds_tolerance),
    }
    if modulators:
        context["metamo"] = {name: float(modulators[name]) for name in CONTEXT_MODULATORS}
    return context
