"""One SubRep decision on MO-LunarLander as one OmegaClaw explanation request.

The MetaMo loop certifies every candidate afresh on each start, so a decision is
a list of candidates with their deltas and verdicts, the weights SubRep scored
them with, and the PDS tolerance the gate used. This module turns that into a
`RecommendationRequest`:

* each admitted candidate becomes `SkillEvidence`, its score recomputed from the
  weights;
* each rejected candidate becomes a `GATE_FAILED` exclusion whose reason names
  the check that rejected it: the task-failure guard or the gates;
* the contract builds its own decision from the admitted scores, and that
  decision must name SubRep's pick, or abstain when SubRep abstained.

The loop runs in one of two modes (bridge/mdn_controller.py), and a request
describes the certificates of the mode the step ran in:

* the direct mapping, and an MDN-mode step whose prediction was refused: PDS
  over the full simplex. An admitted skill is CDS when delta_r + min(delta_n)
  >= 0 and PDS otherwise, over the full simplex (`FULL_SIMPLEX`).
* the MDN mode: the step's `MdnCertification` says what the gates checked. PDS
  over the MDN's region W_x is `MDN_WX`, with the region; PDS over the full
  simplex is `FULL_SIMPLEX`. A skill the CVaR gate admitted after PDS rejected
  it is `CVAR`, with its CVaR evidence and the MDN's distribution.
* the direct mapping with a CVaR gate: an `MdnCertification` of the full
  simplex, with the distribution of the MDN the pipeline runs CVaR with. With
  PDS or CVaR, a skill CVaR admitted after PDS rejected it is `CVAR`; when CVaR
  decides alone (`cvar_alone`), every admitted skill is `CVAR`, and its base
  gate's own margin can be of any sign.

Candidates come from two sources: the controller's records during a live run
(`candidates_from_records`) and a recorded evaluation step
(`candidates_from_step`). Both become the same `Candidate` form first, so one
builder serves both.

The objective ids are passed in, so nothing here assumes two objectives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

from bridge.epsilon_scale import TASK_FAILURE
from utils.support_geometry import worst_case_over_support_region

from integration.omegaclaw.contracts import (
    CertifiedWeightRegion,
    CvarEvidence,
    ObjectiveWeight,
    RecommendationRequest,
    RiskBudget,
    SkillEvidence,
    SkillExclusion,
)

LUNAR_LANDER_OBJECTIVES = ("Safety", "Fuel")
EVIDENCE_LABEL = "OBSERVED"
WEIGHT_REGION = "FULL_SIMPLEX"
MDN_WEIGHT_REGION = "MDN_WX"
CVAR_ROUTE = "CVAR"
# The two values of the request's `mode`: the two modes of bridge/mdn_controller.py.
DIRECT_MODE = "direct"
MDN_MODE = "mdn"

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
MDN_REGION_PDS_CVAR_REASON = (
    "Rejected by the PDS gate over the MDN region and by the CVaR gate: its reward change "
    "plus its worst objective change within the region is below the negative PDS "
    "tolerance, and the average of its lowest scores under the MDN distribution is below zero."
)
PDS_CVAR_REASON = (
    "Rejected by the PDS gate and by the CVaR gate: its reward change plus its worst "
    "objective change is below the negative PDS tolerance, and the average of its lowest "
    "scores under the MDN distribution is below zero."
)
CVAR_REASON = (
    "Rejected by the CVaR gate: the average of its lowest scores under the MDN distribution "
    "is below zero."
)

# The modulators that set the budgets; the context carries these when the arm has them.
CONTEXT_MODULATORS = ("securing", "threshold", "approach")
# How close a margin this module computes must be to the pipeline's own.
_MARGIN_TOLERANCE = 1e-6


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
    """One certified candidate, as both sources describe it.

    `route`, `margin` and `cvar` come from an MDN-mode step: the pipeline's
    admission route ("PDS", or "CVAR" for a skill CVaR alone admitted), its own
    admission margin, and, for a CVaR admission, the CVaR evidence (without the
    base gate's margin, which the builder computes).
    """

    skill_id: str
    delta_r: float
    delta_n: tuple[float, ...]
    admitted: bool
    task_failure: bool = False
    route: Optional[str] = None
    margin: Optional[float] = None
    cvar: Optional[CvarEvidence] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "delta_r", float(self.delta_r))
        object.__setattr__(self, "delta_n", tuple(float(v) for v in self.delta_n))
        object.__setattr__(self, "admitted", bool(self.admitted))
        object.__setattr__(self, "task_failure", bool(self.task_failure))
        if self.admitted and self.task_failure:
            raise ValueError(f"{self.skill_id!r} cannot be both admitted and a task failure")
        if self.route is not None:
            object.__setattr__(self, "route", str(self.route).upper())
        if self.margin is not None:
            object.__setattr__(self, "margin", float(self.margin))
        if self.route == CVAR_ROUTE and not self.admitted:
            raise ValueError(f"{self.skill_id!r} has the CVAR route but is not admitted")
        if (self.cvar is not None) != (self.route == CVAR_ROUTE):
            raise ValueError(f"{self.skill_id!r} needs CVaR evidence exactly when its route is CVAR")

    @property
    def raw_margin(self) -> float:
        """delta_r + min(delta_n): the margin over the full weight simplex."""
        return self.delta_r + min(self.delta_n)


@dataclass(frozen=True)
class MdnCertification:
    """What the gates checked on one step where an MDN took part.

    That is an MDN-mode step whose prediction was used, or a direct-mapping
    step whose pipeline runs a CVaR gate.

    Args:
        psi: the MDN's input on this step (bridge/mdn_context.py in the MDN
            mode; the start observation in the direct mapping).
        concentration: the Dirichlet concentration the MDN predicted.
        support: the support values s of the MDN's region W_x = {w in the
            simplex : w_i <= s_i}, in objective order; 1 for every objective
            when the PDS gate checks the full simplex.
        region: the PDS gate checked W_x; otherwise the full simplex.
        cvar: the CVaR gate could admit a skill.
        cvar_alone: the CVaR verdict alone decided, so every admitted skill is
            a CVaR admission, whatever the base gate's own margin.

    In the MDN mode the first two flags are the step's arm in
    `bridge.mdn_controller.MDN_MODES`.
    """

    psi: tuple[float, ...]
    concentration: tuple[float, ...]
    support: tuple[float, ...]
    region: bool
    cvar: bool
    cvar_alone: bool = False

    def __post_init__(self) -> None:
        for name in ("psi", "concentration", "support"):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        if len(self.concentration) != len(self.support):
            raise ValueError(
                f"{len(self.concentration)} concentration values but {len(self.support)} support values"
            )
        object.__setattr__(self, "region", bool(self.region))
        object.__setattr__(self, "cvar", bool(self.cvar))
        object.__setattr__(self, "cvar_alone", bool(self.cvar_alone))
        if self.cvar_alone and not self.cvar:
            raise ValueError("cvar_alone needs a CVaR gate")

    def raw_margin(self, candidate: Candidate) -> float:
        """delta_r plus the worst objective change over the weights the PDS gate checked.

        The support values are used in single precision, as the pipeline
        receives them from the model, so the margin is the pipeline's own.
        """
        if not self.region:
            return candidate.raw_margin
        support = np.asarray(self.support, dtype=np.float32)
        return candidate.delta_r + worst_case_over_support_region(np.asarray(candidate.delta_n), support)

    def weight_region(self) -> CertifiedWeightRegion:
        """The region a certificate from this step records.

        PDS over W_x records W_x. A CVaR certificate of a full-simplex arm
        records the full simplex as its region, with the MDN's concentration,
        as the pipeline's certificate does (utils/mdn_runtime_pipeline.py).
        """
        size = len(self.support)
        return CertifiedWeightRegion(
            certification_context=self.psi,
            mdn_alpha=self.concentration,
            wx_support_directions=tuple(tuple(float(i == j) for j in range(size)) for i in range(size)),
            wx_support_values=self.support if self.region else (1.0,) * size,
        )

    def rejection_reason(self) -> str:
        if self.cvar_alone:
            return CVAR_REASON
        if self.cvar:
            return MDN_REGION_PDS_CVAR_REASON if self.region else PDS_CVAR_REASON
        return PDS_REASON


def _cvar_for(item: Any, skill_id: str, cvar_evidence: Optional[Callable[[Any], CvarEvidence]]) -> CvarEvidence:
    if cvar_evidence is None:
        raise ValueError(
            f"{skill_id!r} was admitted by CVaR alone, and its CVaR evidence was not supplied"
        )
    return cvar_evidence(item)


def candidates_from_records(
    records: Iterable[Any],
    cvar_evidence: Optional[Callable[[Any], CvarEvidence]] = None,
    route_of: Optional[Callable[[Any], Optional[str]]] = None,
) -> list[Candidate]:
    """The controller's records for one step: its verdicts and task-failure marks.

    An admitted record keeps its admission route and the pipeline's margin.
    `cvar_evidence` gives a CVaR admission's evidence from its record; the
    caller supplies it, because it knows the pipeline (`controller.py`).
    `route_of` gives an admitted record's route when its metadata does not
    carry one: a pipeline that records no gate verdicts keeps the route only on
    its stored result.
    """
    candidates = []
    for record in records:
        metadata = getattr(record, "metadata", None) or {}
        admitted = bool(getattr(record, "is_certified", False))
        route = metadata.get("admission_route") if admitted else None
        if admitted and route is None and route_of is not None:
            route = route_of(record)
        candidates.append(
            Candidate(
                skill_id=record.skill_id,
                delta_r=record.delta_r,
                delta_n=tuple(record.delta_n),
                admitted=admitted,
                task_failure=metadata.get("rejection_reason") == TASK_FAILURE,
                route=route,
                margin=getattr(record, "admission_margin", None) if admitted else None,
                cvar=_cvar_for(record, record.skill_id, cvar_evidence) if route == CVAR_ROUTE else None,
            )
        )
    return candidates


def candidates_from_step(
    step: Mapping[str, Any],
    cvar_evidence: Optional[Callable[[Mapping[str, Any]], CvarEvidence]] = None,
) -> list[Candidate]:
    """A recorded evaluation step's candidates, with their admission route when recorded.

    A record holds no CVaR value, so `cvar_evidence` computes a CVaR
    admission's evidence again from its recorded candidate (`replay.py`).
    """
    candidates = []
    for c in step["candidates"]:
        route = c.get("admission_route") if c["admitted"] else None
        candidates.append(
            Candidate(
                skill_id=c["skill_id"],
                delta_r=c["delta_r"],
                delta_n=tuple(c["delta_n"]),
                admitted=c["admitted"],
                task_failure=c.get("task_failure", False),
                route=route,
                cvar=_cvar_for(c, c["skill_id"], cvar_evidence) if route == CVAR_ROUTE else None,
            )
        )
    return candidates


def _check_pipeline_margin(candidate: Candidate, expected: float, what: str) -> None:
    if candidate.margin is None:
        return
    if not math.isclose(candidate.margin, expected, rel_tol=_MARGIN_TOLERANCE, abs_tol=_MARGIN_TOLERANCE):
        raise ValueError(
            f"{candidate.skill_id!r}: the pipeline's margin {candidate.margin!r} is not the "
            f"{what} {expected!r} this request would report"
        )


def _evidence(
    candidate: Candidate,
    weights: Mapping[str, float],
    objective_ids: Sequence[str],
    tolerance: float,
    certification: Optional[MdnCertification] = None,
) -> SkillEvidence:
    deltas = dict(zip(objective_ids, candidate.delta_n))
    # The contract's own formula and order, so its exact check passes.
    score = candidate.delta_r + sum(weights[name] * deltas[name] for name in weights)
    common = dict(
        skill_id=candidate.skill_id,
        score=float(score),
        delta_r=candidate.delta_r,
        objective_deltas=deltas,
        evidence_label=EVIDENCE_LABEL,
    )
    if certification is None:
        if candidate.route == CVAR_ROUTE:
            raise ValueError(f"{candidate.skill_id!r} was admitted by CVaR on a step without an MDN prediction")
        raw = candidate.raw_margin
    else:
        raw = certification.raw_margin(candidate)
    base_margin = raw + tolerance

    if candidate.route == CVAR_ROUTE:
        if not certification.cvar:
            raise ValueError(f"{candidate.skill_id!r} was admitted by CVaR on a step where CVaR does not admit")
        # Where the base gate or CVaR admits, CVAR means the base gate rejected the
        # skill. Where CVaR decides alone, the base gate's verdict does not count.
        if base_margin >= 0.0 and not certification.cvar_alone:
            raise ValueError(
                f"{candidate.skill_id!r} is marked admitted by CVaR alone but its PDS margin "
                f"{base_margin!r} passes the PDS gate"
            )
        cvar = replace(candidate.cvar, base_margin=float(base_margin))
        _check_pipeline_margin(candidate, cvar.cvar_value, "CVaR value")
        return SkillEvidence(
            **common,
            gate_type="CVAR",
            admission_margin=cvar.cvar_value,
            epsilon=float(tolerance),
            weight_region_type=MDN_WEIGHT_REGION,
            weight_region=certification.weight_region(),
            cvar_evidence=cvar,
        )

    cds = raw >= 0.0
    margin = raw if cds else base_margin
    if margin < 0.0:
        raise ValueError(
            f"{candidate.skill_id!r} is marked admitted but its PDS margin "
            f"{raw!r} is below the negative tolerance {-tolerance!r}"
        )
    on_region = certification is not None and certification.region
    if certification is not None:
        # The pipeline's PDS margin includes the tolerance (certification/pds_test.py).
        _check_pipeline_margin(candidate, base_margin, "PDS margin")
    return SkillEvidence(
        **common,
        gate_type="CDS" if cds else "PDS",
        admission_margin=float(margin),
        epsilon=0.0 if cds else float(tolerance),
        weight_region_type=MDN_WEIGHT_REGION if on_region else WEIGHT_REGION,
        weight_region=certification.weight_region() if on_region else None,
    )


def _exclusion(candidate: Candidate, certification: Optional[MdnCertification] = None) -> SkillExclusion:
    if candidate.task_failure:
        reason = GUARD_REASON
    elif certification is None:
        reason = PDS_REASON
    else:
        reason = certification.rejection_reason()
    return SkillExclusion(
        skill_id=candidate.skill_id,
        reason_code="GATE_FAILED",
        reason=reason,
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
    certification: Optional[MdnCertification] = None,
) -> RecommendationRequest:
    """One decision as a validated request whose decision is SubRep's own.

    Args:
        objective_ids: the objective names, in the order of `weights` and of
            every candidate's delta_n.
        weights: the weights SubRep scored this decision with.
        tolerance: the PDS tolerance the gate used, in delta units.
        candidates: every candidate of the step, admitted or not.
        selected_skill_id: SubRep's pick; None when it abstained.
        certification: what the gates checked on an MDN-mode step whose
            prediction was used; None for the direct mapping and refused steps.

    Raises:
        ValueError: lengths disagree, a skill id repeats, an admitted candidate
            lies outside the tolerance, a CVaR admission passes PDS or comes
            from a step where CVaR cannot admit, or a margin differs from the
            pipeline's own.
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
    if certification is not None and len(certification.support) != len(objective_ids):
        raise ValueError(
            f"the MDN region has {len(certification.support)} objectives, expected {len(objective_ids)}"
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
        (
            _evidence(c, weight_by_id, objective_ids, tolerance, certification)
            for c in candidates
            if c.admitted
        ),
        key=lambda skill: skill.skill_id,
    )
    exclusions = sorted(
        (_exclusion(c, certification) for c in candidates if not c.admitted),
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
    mode: Optional[str] = None,
    prediction_refused: Optional[bool] = None,
    cvar_tail_level: Optional[float] = None,
) -> dict[str, Any]:
    """The few facts about a decision that the evidence does not already hold.

    Kept small on purpose: every number here is one an explanation may quote,
    and one a wrong claim can match by chance. The CVaR tail level is included
    only where CVaR can admit, the MDN mode; MetaMo's own weights are left out
    of an MDN-mode request, because that step did not score with them. There is
    no flight result: the explanation is asked for before the flight.

    Args:
        decision_seed: the start the candidates were certified on.
        flight_seed: the start the selected skill flies from: the decision
            seed in same-seed runs, the decision seed plus the run's offset in
            held-out runs.
        pds_epsilon: the epsilon the gate used: MetaMo's in the arms where
            MetaMo sets the budget, the fixed one otherwise.
        modulators: MetaMo's modulators, when the arm has them; omitted
            otherwise.
        mode: "mdn" or "direct", the loop's mode; omitted when not given.
        prediction_refused: in the MDN mode, whether the MDN's prediction was
            refused, so the step ran as the direct mapping.
        cvar_tail_level: MetaMo's CVaR tail level, on steps where CVaR can admit.
    """
    context: dict[str, Any] = {
        "environment": "MO-LunarLander",
        "decision_step": int(decision_step),
        "decision_seed": int(decision_seed),
        "flight_seed": int(flight_seed),
        "pds_epsilon": float(pds_epsilon),
        "pds_tolerance": float(pds_tolerance),
    }
    if mode is not None:
        if mode not in (DIRECT_MODE, MDN_MODE):
            raise ValueError(f"mode must be {DIRECT_MODE!r} or {MDN_MODE!r}, got {mode!r}")
        context["mode"] = mode
    if prediction_refused is not None:
        context["prediction_refused"] = bool(prediction_refused)
    if cvar_tail_level is not None:
        context["cvar_tail_level"] = float(cvar_tail_level)
    if modulators:
        context["metamo"] = {name: float(modulators[name]) for name in CONTEXT_MODULATORS}
    return context
