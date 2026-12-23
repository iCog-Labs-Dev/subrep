"""Versioned JSON contracts for SubRep decisions and Omega explanations."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from math import isclose, isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any, Mapping

from .alternatives import SkillTerms, alternative_conditions


REQUEST_SCHEMA_VERSION = "subrep.omegaclaw.explanation.request.v5"
RESPONSE_SCHEMA_VERSION = "subrep.omegaclaw.explanation.response.v1"
AUDIT_SCHEMA_VERSION = "subrep.omegaclaw.explanation.audit.v4"
SELECTION_RULE = "MAX_FINAL_SELECTION_SCORE"
TIE_BREAKER = "LEXICOGRAPHIC_SKILL_ID"
INTEGRATION_MODE = "EXPLANATION_ONLY"
SELECTION_BASIS = "SUBREP_DECISION"
NO_ADMISSIBLE_SKILLS = "NO_ADMISSIBLE_SKILLS"
# Room to describe a decision with all five exclusion stages: correct live answers
# for that case ran from 921 to 1214 characters.
MAX_EXPLANATION_CHARS = 1500
VALID_ADVISORY_CONCERN_CODES = {
    "SMALL_SCORE_GAP",
    "NEGATIVE_OBJECTIVE_TRADEOFF",
    "PDS_EPSILON_USED",
    "LOW_CERTIFICATE_MARGIN",
    "HIGH_PRIORITY_OBJECTIVE_DECLINE",
    "CVAR_ONLY_ADMISSION",
}
VALID_EVIDENCE_LABELS = {"OBSERVED", "SYNTHETIC"}
# CVAR names a skill the CVaR gate admitted after its base gate (CDS or PDS) rejected it.
VALID_GATE_TYPES = {"CDS", "PDS", "CVAR"}
VALID_WEIGHT_REGION_TYPES = {"FULL_SIMPLEX", "MDN_WX"}
VALID_OUTCOME_STATUSES = {
    "accepted",
    "abstained",
    "invalid_response",
    "backend_error",
    # SubRep could not turn its own evidence into a prompt, so Omega was never asked.
    "request_error",
}
# The statuses whose outcome carries an accepted Omega explanation.
EXPLAINED_OUTCOME_STATUSES = {"accepted", "abstained"}

CERTIFICATION_STAGE = "CERTIFICATION"
RUNTIME_ADMISSIBILITY_STAGE = "RUNTIME_ADMISSIBILITY"
RISK_BUDGET_STAGE = "RISK_BUDGET"
OPERATOR_STAGE = "OPERATOR"
OBJECTIVE_COMPATIBILITY_STAGE = "OBJECTIVE_COMPATIBILITY"


@dataclass(frozen=True)
class ExclusionReason:
    """The SubRep stage that removes a skill for one reason code, and what it means."""

    stage: str
    description: str


# Descriptions avoid apostrophes because Omega rewrites them before its model sees the text.
EXCLUSION_REASONS: Mapping[str, ExclusionReason] = MappingProxyType(
    {
        "GATE_FAILED": ExclusionReason(
            CERTIFICATION_STAGE,
            "Failed the SubRep certification gates (CDS, PDS or CVaR), so it holds no certificate.",
        ),
        "LIBRARY_REVERIFICATION_FAILED": ExclusionReason(
            CERTIFICATION_STAGE,
            "Failed SubRep re-verification of its certificate at the skill library, "
            "so it holds no valid certificate.",
        ),
        "NOT_RUNTIME_ADMISSIBLE": ExclusionReason(
            RUNTIME_ADMISSIBILITY_STAGE,
            "Holds a SubRep certificate, but the runtime admissibility check did not "
            "admit it for the current objective weights. This is not a certification failure.",
        ),
        "RISK_BUDGET_EXCEEDED": ExclusionReason(
            RISK_BUDGET_STAGE,
            "Holds a SubRep certificate and is runtime admissible, but its certificate "
            "epsilon exceeds the local risk budget of this request. This is not a "
            "certification failure.",
        ),
        "INSUFFICIENT_ADMISSION_MARGIN": ExclusionReason(
            RISK_BUDGET_STAGE,
            "Holds a SubRep certificate and is runtime admissible, but its admission "
            "margin is below the local minimum of this request. This is not a "
            "certification failure.",
        ),
        "OPERATOR_EXCLUSION": ExclusionReason(
            OPERATOR_STAGE,
            "Removed by an explicit operator instruction for this request. This is not a "
            "certification, runtime admissibility, or risk budget result.",
        ),
        "OBJECTIVE_DIMENSION_MISMATCH": ExclusionReason(
            OBJECTIVE_COMPATIBILITY_STAGE,
            "Holds a SubRep certificate for a different number of objectives than this "
            "request, so its evidence cannot be scored here. This is not a certification "
            "failure.",
        ),
    }
)
EXCLUSION_STAGES = frozenset(reason.stage for reason in EXCLUSION_REASONS.values())


def canonical_evidence_ref(reference: str) -> str:
    """Write an evidence path in dotted form: "exclusions[0].stage" is "exclusions.0.stage".

    Models often index lists with brackets. Both forms name the same field, so the
    bracket form is accepted and stored dotted; a path that does not exist is still rejected.
    """

    return re.sub(r"\[(\d+)\]", r".\1", reference)


def _non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _finite(value: float, field_name: str) -> float:
    numeric = float(value)
    if not isfinite(numeric):
        raise ValueError(f"{field_name} must be finite")
    return numeric


_CONTEXT_ITEM_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")


def _context_item_id(item_id: Any, group: str) -> str:
    """A context item ID is part of evidence paths and a MeTTa field name, so it is an identifier."""

    if not isinstance(item_id, str) or not _CONTEXT_ITEM_ID.fullmatch(item_id):
        raise ValueError(
            f"{group} item IDs must be identifiers (letters, digits, _ or -, without dots), "
            f"got {item_id!r}"
        )
    return item_id


def _json_safe(value: Any, field_name: str) -> None:
    _string_keys(value, field_name)
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be JSON serializable") from exc


def _string_keys(value: Any, path: str) -> None:
    """JSON would turn a key 1 into "1", merging it with a "1" already there, and MeTTa
    cannot name a field 1, so only string keys keep the two forms and the audit equal."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings, got {key!r}")
            _string_keys(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _string_keys(child, f"{path}.{index}")


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(child) for key, child in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(child) for child in value)
    return value


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_json(child) for child in value]
    return value


@dataclass(frozen=True)
class ObjectiveWeight:
    """One named objective and its normalized decision weight."""

    objective_id: str
    weight: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "objective_id", _non_empty(self.objective_id, "objective_id"))
        weight = _finite(self.weight, "weight")
        if weight < 0.0:
            raise ValueError("weight must be non-negative")
        object.__setattr__(self, "weight", weight)


@dataclass(frozen=True)
class RiskBudget:
    """Additional local limits applied after SubRep admissibility checks."""

    max_certificate_epsilon: float | None = None
    minimum_admission_margin: float | None = None

    def __post_init__(self) -> None:
        if self.max_certificate_epsilon is not None:
            maximum = _finite(self.max_certificate_epsilon, "max_certificate_epsilon")
            if maximum < 0.0:
                raise ValueError("max_certificate_epsilon must be non-negative")
            object.__setattr__(self, "max_certificate_epsilon", maximum)
        if self.minimum_admission_margin is not None:
            minimum = _finite(self.minimum_admission_margin, "minimum_admission_margin")
            if minimum < 0.0:
                raise ValueError("minimum_admission_margin must be non-negative")
            object.__setattr__(
                self,
                "minimum_admission_margin",
                minimum,
            )


@dataclass(frozen=True)
class CertificateProvenance:
    """Where and how SubRep certified a skill: the measured history behind its evidence."""

    environment: str
    baseline_id: str
    episode_length: int
    seed: int
    gamma: float
    timestamp: str
    version: str

    def __post_init__(self) -> None:
        for name in ("environment", "baseline_id", "version"):
            object.__setattr__(self, name, _non_empty(getattr(self, name), name))
        for name in ("episode_length", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer, got {value!r}")
        if self.episode_length <= 0:
            raise ValueError(f"episode_length must be positive, got {self.episode_length}")
        gamma = _finite(self.gamma, "gamma")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        object.__setattr__(self, "gamma", gamma)
        timestamp = _non_empty(self.timestamp, "timestamp")
        try:
            datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"timestamp must be ISO-8601, got {timestamp!r}") from exc
        object.__setattr__(self, "timestamp", timestamp)


def _finite_numbers(values: Any, field_name: str) -> tuple[float, ...]:
    """A sequence of real numbers (numpy included), never a string or a mapping."""

    try:
        if isinstance(values, (str, bytes, Mapping)):
            raise TypeError
        items = tuple(values)
    except TypeError:
        items = None
    if items is None or not all(
        isinstance(value, Real) and not isinstance(value, bool) for value in items
    ):
        raise ValueError(f"{field_name} must be finite numbers, got {values!r}")
    numbers = tuple(float(value) for value in items)
    if not numbers:
        raise ValueError(f"{field_name} must not be empty")
    if not all(isfinite(value) for value in numbers):
        raise ValueError(f"{field_name} must be finite, got {numbers}")
    return numbers


@dataclass(frozen=True)
class CertifiedWeightRegion:
    """The weight region an MDN_WX certificate was issued for, copied from the certificate.

    The gates certify the skill for every weight vector w on the simplex with
    w_i <= wx_support_values[i], objectives in objective_order. An explanation needs it to
    say where the certificate holds; it never affects ranking.
    """

    certification_context: tuple[float, ...]
    mdn_alpha: tuple[float, ...]
    wx_support_directions: tuple[tuple[float, ...], ...]
    wx_support_values: tuple[float, ...]

    def __post_init__(self) -> None:
        context = _finite_numbers(self.certification_context, "certification_context")
        values = _finite_numbers(self.wx_support_values, "wx_support_values")
        alpha = _finite_numbers(self.mdn_alpha, "mdn_alpha")
        size = len(values)
        if not all(0.0 <= value <= 1.0 for value in values):
            raise ValueError(f"wx_support_values must be in [0, 1], got {values}")
        if sum(values) < 1.0 - 1e-9:
            raise ValueError(
                f"wx_support_values must sum to at least 1, or the region is empty, got {values}"
            )
        if len(alpha) != size:
            raise ValueError(f"mdn_alpha has {len(alpha)} values but the region has {size} objectives")
        if not all(value > 0.0 for value in alpha):
            raise ValueError(f"mdn_alpha must be positive, got {alpha}")
        rows = tuple(self.wx_support_directions)
        if len(rows) != size:
            raise ValueError(f"wx_support_directions must be {size} rows of {size}, got {len(rows)} rows")
        directions = tuple(_finite_numbers(row, "wx_support_directions") for row in rows)
        if any(len(row) != size for row in directions):
            raise ValueError(f"wx_support_directions must be {size} rows of {size}")
        object.__setattr__(self, "certification_context", context)
        object.__setattr__(self, "mdn_alpha", alpha)
        object.__setattr__(self, "wx_support_directions", directions)
        object.__setattr__(self, "wx_support_values", values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "certification_context": list(self.certification_context),
            "mdn_alpha": list(self.mdn_alpha),
            "wx_support_directions": [list(row) for row in self.wx_support_directions],
            "wx_support_values": list(self.wx_support_values),
        }


@dataclass(frozen=True)
class CvarEvidence:
    """The CVaR evidence of a CVAR skill, copied from its CVAR certificate.

    The CVaR gate averages the lowest `cvar_confidence` share of the scores
    delta_r + w . delta_n over `cvar_samples` weights w drawn from the MDN's
    Dirichlet distribution (the skill's weight_region.mdn_alpha), from `cvar_seed`.
    That average, `cvar_value`, is at least 0, and is the skill's admission
    margin. `base_margin` is the base gate's own margin: negative, because the
    base gate did not admit the skill. The fields mirror the certificate's
    (certification/certificate_schema.py), so the value can be computed again.
    """

    cvar_value: float
    cvar_confidence: float
    cvar_samples: int
    cvar_seed: int
    base_margin: float | None = None

    def __post_init__(self) -> None:
        value = _finite(self.cvar_value, "cvar_value")
        if value < 0.0:
            raise ValueError(f"cvar_value must be non-negative, got {value}")
        object.__setattr__(self, "cvar_value", value)
        confidence = _finite(self.cvar_confidence, "cvar_confidence")
        if not 0.0 < confidence <= 1.0:
            raise ValueError(f"cvar_confidence must be in (0, 1], got {confidence}")
        object.__setattr__(self, "cvar_confidence", confidence)
        for name in ("cvar_samples", "cvar_seed"):
            number = getattr(self, name)
            if isinstance(number, bool) or not isinstance(number, int):
                raise ValueError(f"{name} must be an integer, got {number!r}")
        if self.cvar_samples < 10:
            raise ValueError(f"cvar_samples must be at least 10, got {self.cvar_samples}")
        if self.cvar_seed < 0:
            raise ValueError(f"cvar_seed must be non-negative, got {self.cvar_seed}")
        if self.base_margin is not None:
            base_margin = _finite(self.base_margin, "base_margin")
            if base_margin >= 0.0:
                raise ValueError(
                    f"base_margin must be negative: the base gate did not admit the skill, got {base_margin}"
                )
            object.__setattr__(self, "base_margin", base_margin)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "cvar_value": self.cvar_value,
            "cvar_confidence": self.cvar_confidence,
            "cvar_samples": self.cvar_samples,
            "cvar_seed": self.cvar_seed,
        }
        if self.base_margin is not None:
            payload["base_margin"] = self.base_margin
        return payload


@dataclass(frozen=True)
class SkillEvidence:
    """SubRep-owned evidence for one locally admitted recommendation option."""

    skill_id: str
    score: float
    delta_r: float
    objective_deltas: Mapping[str, float]
    gate_type: str
    admission_margin: float
    epsilon: float
    weight_region_type: str
    evidence_label: str = "OBSERVED"
    provenance: CertificateProvenance | None = None
    weight_region: CertifiedWeightRegion | None = None
    cvar_evidence: CvarEvidence | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "skill_id", _non_empty(self.skill_id, "skill_id"))
        if self.provenance is not None and not isinstance(self.provenance, CertificateProvenance):
            raise ValueError("provenance must be a CertificateProvenance or None")
        object.__setattr__(self, "score", _finite(self.score, "score"))
        object.__setattr__(self, "delta_r", _finite(self.delta_r, "delta_r"))
        gate_type = _non_empty(self.gate_type, "gate_type").upper()
        if gate_type not in VALID_GATE_TYPES:
            raise ValueError(f"gate_type must be one of {VALID_GATE_TYPES}")
        object.__setattr__(self, "gate_type", gate_type)
        weight_region_type = _non_empty(
            self.weight_region_type, "weight_region_type"
        ).upper()
        if weight_region_type not in VALID_WEIGHT_REGION_TYPES:
            raise ValueError(
                f"weight_region_type must be one of {VALID_WEIGHT_REGION_TYPES}"
            )
        object.__setattr__(
            self,
            "weight_region_type",
            weight_region_type,
        )
        admission_margin = _finite(self.admission_margin, "admission_margin")
        if admission_margin < 0.0:
            raise ValueError("admission_margin must be non-negative")
        object.__setattr__(self, "admission_margin", admission_margin)
        epsilon = _finite(self.epsilon, "epsilon")
        if epsilon < 0.0:
            raise ValueError("epsilon must be non-negative")
        object.__setattr__(self, "epsilon", epsilon)

        deltas = {
            _non_empty(key, "objective_deltas key"): _finite(value, "objective delta")
            for key, value in self.objective_deltas.items()
        }
        if not deltas:
            raise ValueError("objective_deltas must not be empty")
        object.__setattr__(self, "objective_deltas", MappingProxyType(deltas))
        self._check_weight_region()
        self._check_cvar_evidence()

        label = _non_empty(self.evidence_label, "evidence_label").upper()
        if label not in VALID_EVIDENCE_LABELS:
            raise ValueError(f"evidence_label must be one of {VALID_EVIDENCE_LABELS}")
        object.__setattr__(self, "evidence_label", label)

    def _check_weight_region(self) -> None:
        """An MDN_WX certificate holds only on its region, so its evidence must carry it."""

        region = self.weight_region
        if region is not None and not isinstance(region, CertifiedWeightRegion):
            raise ValueError("weight_region must be a CertifiedWeightRegion or None")
        if self.weight_region_type == "MDN_WX" and region is None:
            raise ValueError(f"MDN_WX skill {self.skill_id!r} needs its weight_region")
        if self.weight_region_type == "FULL_SIMPLEX" and region is not None:
            raise ValueError(f"FULL_SIMPLEX skill {self.skill_id!r} cannot have a weight_region")
        if region is not None and len(region.wx_support_values) != len(self.objective_deltas):
            raise ValueError(
                f"weight_region has {len(region.wx_support_values)} objectives but "
                f"{self.skill_id!r} has {len(self.objective_deltas)}"
            )

    def _check_cvar_evidence(self) -> None:
        """A CVAR skill carries its CVaR evidence and MDN region; no other skill carries CVaR evidence.

        As on a CVAR certificate (validate_cvar_certificate), the CVaR is taken over the
        MDN's distribution, so the skill is MDN_WX, and its admission margin is its CVaR value.
        """

        evidence = self.cvar_evidence
        if evidence is not None and not isinstance(evidence, CvarEvidence):
            raise ValueError("cvar_evidence must be a CvarEvidence or None")
        if self.gate_type != "CVAR":
            if evidence is not None:
                raise ValueError(f"{self.gate_type} skill {self.skill_id!r} cannot have cvar_evidence")
            return
        if evidence is None:
            raise ValueError(f"CVAR skill {self.skill_id!r} needs its cvar_evidence")
        if self.weight_region_type != "MDN_WX":
            raise ValueError(
                f"CVAR skill {self.skill_id!r} must be MDN_WX: its CVaR is taken over the MDN distribution"
            )
        if self.admission_margin != evidence.cvar_value:
            raise ValueError(
                f"CVAR skill {self.skill_id!r} admission_margin must equal its cvar_value"
            )


@dataclass(frozen=True)
class SkillExclusion:
    """A SubRep-owned reason that a skill is not eligible for recommendation."""

    skill_id: str
    reason_code: str
    reason: str
    evidence_label: str = "OBSERVED"

    def __post_init__(self) -> None:
        object.__setattr__(self, "skill_id", _non_empty(self.skill_id, "skill_id"))
        reason_code = _non_empty(self.reason_code, "reason_code").upper()
        if reason_code not in EXCLUSION_REASONS:
            raise ValueError(
                f"reason_code must be one of {sorted(EXCLUSION_REASONS)}, got {reason_code!r}"
            )
        object.__setattr__(self, "reason_code", reason_code)
        object.__setattr__(self, "reason", _non_empty(self.reason, "reason"))
        label = _non_empty(self.evidence_label, "evidence_label").upper()
        if label not in VALID_EVIDENCE_LABELS:
            raise ValueError(f"evidence_label must be one of {VALID_EVIDENCE_LABELS}")
        object.__setattr__(self, "evidence_label", label)

    @property
    def stage(self) -> str:
        return EXCLUSION_REASONS[self.reason_code].stage

    @property
    def stage_description(self) -> str:
        return EXCLUSION_REASONS[self.reason_code].description

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "stage": self.stage,
            "stage_description": self.stage_description,
        }


@dataclass(frozen=True)
class SubRepDecision:
    """Authoritative selection or abstention computed entirely by SubRep."""

    selected_skill_id: str | None
    selected_score: float | None
    runner_up_skill_id: str | None
    runner_up_score: float | None
    score_gap: float | None
    abstain: bool
    reason_code: str | None = None
    selection_rule: str = SELECTION_RULE
    tie_breaker: str = TIE_BREAKER

    def __post_init__(self) -> None:
        if not isinstance(self.abstain, bool):
            raise ValueError("abstain must be bool")
        if self.selection_rule != SELECTION_RULE:
            raise ValueError(f"selection_rule must be {SELECTION_RULE!r}")
        if self.tie_breaker != TIE_BREAKER:
            raise ValueError(f"tie_breaker must be {TIE_BREAKER!r}")

        if self.abstain:
            if any(
                value is not None
                for value in (
                    self.selected_skill_id,
                    self.selected_score,
                    self.runner_up_skill_id,
                    self.runner_up_score,
                    self.score_gap,
                )
            ):
                raise ValueError("abstaining decisions must not contain selected or runner-up values")
            if self.reason_code != NO_ADMISSIBLE_SKILLS:
                raise ValueError(f"abstaining reason_code must be {NO_ADMISSIBLE_SKILLS!r}")
            return

        object.__setattr__(
            self,
            "selected_skill_id",
            _non_empty(self.selected_skill_id, "selected_skill_id"),
        )
        object.__setattr__(
            self,
            "selected_score",
            _finite(self.selected_score, "selected_score"),
        )
        if self.reason_code is not None:
            raise ValueError("non-abstaining decisions must have reason_code == None")

        if self.runner_up_skill_id is None:
            if self.runner_up_score is not None or self.score_gap is not None:
                raise ValueError("runner_up_score and score_gap require runner_up_skill_id")
            return

        runner_id = _non_empty(self.runner_up_skill_id, "runner_up_skill_id")
        if runner_id == self.selected_skill_id:
            raise ValueError("runner_up_skill_id must differ from selected_skill_id")
        runner_score = _finite(self.runner_up_score, "runner_up_score")
        score_gap = _finite(self.score_gap, "score_gap")
        if score_gap < 0.0:
            raise ValueError("score_gap must be non-negative")
        if not isclose(
            score_gap,
            float(self.selected_score) - runner_score,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError("score_gap must equal selected_score - runner_up_score")
        object.__setattr__(self, "runner_up_skill_id", runner_id)
        object.__setattr__(self, "runner_up_score", runner_score)
        object.__setattr__(self, "score_gap", score_gap)


def build_subrep_decision(skills: tuple[SkillEvidence, ...]) -> SubRepDecision:
    """Create the authoritative decision using SubRep's stable score ordering."""

    ranked = sorted(skills, key=lambda skill: (-skill.score, skill.skill_id))
    if not ranked:
        return SubRepDecision(
            selected_skill_id=None,
            selected_score=None,
            runner_up_skill_id=None,
            runner_up_score=None,
            score_gap=None,
            abstain=True,
            reason_code=NO_ADMISSIBLE_SKILLS,
        )
    selected = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    return SubRepDecision(
        selected_skill_id=selected.skill_id,
        selected_score=selected.score,
        runner_up_skill_id=runner_up.skill_id if runner_up else None,
        runner_up_score=runner_up.score if runner_up else None,
        score_gap=selected.score - runner_up.score if runner_up else None,
        abstain=False,
    )


@dataclass(frozen=True)
class RecommendationRequest:
    """Complete immutable SubRep decision sent to OmegaClaw for explanation."""

    request_id: str
    created_at: str
    task_context: Mapping[str, Any]
    objective_weights: tuple[ObjectiveWeight, ...]
    risk_budget: RiskBudget
    admitted_skills: tuple[SkillEvidence, ...]
    subrep_decision: SubRepDecision | None = None
    exclusions: tuple[SkillExclusion, ...] = ()
    evidence_label: str = "OBSERVED"
    # What the user asked for, and what is taken as true without being measured or
    # required. SubRep's caller assigns each item to one of the two; the model never does.
    user_requirements: Mapping[str, Any] = field(default_factory=dict)
    assumptions: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = REQUEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", _non_empty(self.request_id, "request_id"))
        if self.schema_version != REQUEST_SCHEMA_VERSION:
            raise ValueError(f"unsupported request schema_version: {self.schema_version}")
        try:
            created_at = datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        except (AttributeError, ValueError) as exc:
            raise ValueError("created_at must be an ISO-8601 timestamp") from exc
        if created_at.utcoffset() is None:
            raise ValueError("created_at must include a timezone offset")
        if not isinstance(self.task_context, Mapping):
            raise ValueError("task_context must be a mapping")
        task_context = _thaw_json(self.task_context)
        _json_safe(task_context, "task_context")
        object.__setattr__(self, "task_context", _freeze_json(task_context))
        seen_context_ids: set[str] = set()
        for group in ("user_requirements", "assumptions"):
            items = getattr(self, group)
            if not isinstance(items, Mapping):
                raise ValueError(f"{group} must be a mapping")
            for item_id in items:
                _context_item_id(item_id, group)
                if item_id in seen_context_ids:
                    raise ValueError(
                        f"context item {item_id!r} cannot be both a user requirement and an assumption"
                    )
                seen_context_ids.add(item_id)
            values = _thaw_json(items)
            _json_safe(values, group)
            object.__setattr__(self, group, _freeze_json(values))

        if not isinstance(self.risk_budget, RiskBudget):
            raise ValueError("risk_budget must be a RiskBudget")
        label = _non_empty(self.evidence_label, "evidence_label").upper()
        if label not in VALID_EVIDENCE_LABELS:
            raise ValueError(f"evidence_label must be one of {VALID_EVIDENCE_LABELS}")
        object.__setattr__(self, "evidence_label", label)

        objectives = tuple(self.objective_weights)
        if len(objectives) < 2:
            raise ValueError("objective_weights must contain at least two objectives")
        if not all(isinstance(item, ObjectiveWeight) for item in objectives):
            raise ValueError("objective_weights must contain only ObjectiveWeight values")
        objective_ids = [item.objective_id for item in objectives]
        if len(objective_ids) != len(set(objective_ids)):
            raise ValueError("objective_weights must have unique objective_id values")
        if not isclose(sum(item.weight for item in objectives), 1.0, abs_tol=1e-8):
            raise ValueError("objective weights must sum to 1")
        object.__setattr__(self, "objective_weights", objectives)

        admitted = tuple(self.admitted_skills)
        exclusions = tuple(self.exclusions)
        if not all(isinstance(item, SkillEvidence) for item in admitted):
            raise ValueError("admitted_skills must contain only SkillEvidence values")
        if not all(isinstance(item, SkillExclusion) for item in exclusions):
            raise ValueError("exclusions must contain only SkillExclusion values")
        admitted_ids = [item.skill_id for item in admitted]
        excluded_ids = [item.skill_id for item in exclusions]
        if len(admitted_ids) != len(set(admitted_ids)):
            raise ValueError("admitted_skills must have unique skill_id values")
        if len(excluded_ids) != len(set(excluded_ids)):
            raise ValueError("exclusions must have unique skill_id values")
        overlap = set(admitted_ids).intersection(excluded_ids)
        if overlap:
            raise ValueError(f"skills cannot be both admitted and excluded: {sorted(overlap)}")

        weights = {item.objective_id: item.weight for item in objectives}
        for skill in admitted:
            if skill.evidence_label != label:
                raise ValueError(
                    f"skill {skill.skill_id!r} evidence_label must match the request"
                )
            if set(skill.objective_deltas) != set(weights):
                raise ValueError(
                    f"skill {skill.skill_id!r} objective_deltas must match objective_weights"
                )
            expected_score = skill.delta_r + sum(
                weights[name] * skill.objective_deltas[name] for name in weights
            )
            if not isclose(skill.score, expected_score, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"skill {skill.skill_id!r} score does not match delta_r + weighted deltas"
                )
            if (
                self.risk_budget.max_certificate_epsilon is not None
                and skill.epsilon > self.risk_budget.max_certificate_epsilon
            ):
                raise ValueError(
                    f"skill {skill.skill_id!r} exceeds max_certificate_epsilon"
                )
            if (
                self.risk_budget.minimum_admission_margin is not None
                and skill.admission_margin < self.risk_budget.minimum_admission_margin
            ):
                raise ValueError(
                    f"skill {skill.skill_id!r} is below minimum_admission_margin"
                )
        for exclusion in exclusions:
            if exclusion.evidence_label != label:
                raise ValueError(
                    f"exclusion {exclusion.skill_id!r} evidence_label must match the request"
                )
        object.__setattr__(self, "admitted_skills", admitted)
        object.__setattr__(self, "exclusions", exclusions)

        expected_decision = build_subrep_decision(admitted)
        decision = self.subrep_decision or expected_decision
        if not isinstance(decision, SubRepDecision):
            raise ValueError("subrep_decision must be a SubRepDecision")
        if decision != expected_decision:
            raise ValueError("subrep_decision does not match the admitted skill scores")
        object.__setattr__(self, "subrep_decision", decision)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "created_at": self.created_at,
            "mode": INTEGRATION_MODE,
            "subrep_decision": asdict(self.subrep_decision),
            "task_context": _thaw_json(self.task_context),
            "objective_order": [item.objective_id for item in self.objective_weights],
            "admitted_skills": {
                skill.skill_id: {
                    "skill_id": skill.skill_id,
                    "final_selection_score": skill.score,
                }
                for skill in self.admitted_skills
            },
            "risk_budget": asdict(self.risk_budget),
            "exclusions": [item.to_dict() for item in self.exclusions],
            "explanation_evidence": {
                "objective_weights": {
                    item.objective_id: item.weight for item in self.objective_weights
                },
                "skills": {
                    skill.skill_id: {
                        "delta_r": skill.delta_r,
                        "objective_deltas": dict(skill.objective_deltas),
                    }
                    for skill in self.admitted_skills
                },
            },
            "audit_only_certificate_evidence": {
                "instruction": "Do not use these fields to rank or abstain.",
                "skills": {
                    skill.skill_id: {
                        "gate_type": skill.gate_type,
                        "certificate_admission_margin": skill.admission_margin,
                        "epsilon": skill.epsilon,
                        "weight_region_type": skill.weight_region_type,
                        **(skill.weight_region.to_dict() if skill.weight_region else {}),
                        # Only on CVAR skills, so every other request reads as before.
                        **(skill.cvar_evidence.to_dict() if skill.cvar_evidence else {}),
                    }
                    for skill in self.admitted_skills
                },
            },
            "certified_alternatives": self.certified_alternatives(),
            "context": {
                "certificate_records": {
                    skill.skill_id: asdict(skill.provenance)
                    for skill in self.admitted_skills
                    if skill.provenance is not None
                },
                "user_requirements": _thaw_json(self.user_requirements),
                "assumptions": _thaw_json(self.assumptions),
            },
            "evidence_label": self.evidence_label,
        }

    def certified_alternatives(self) -> dict[str, Any]:
        """Conditions under which a lower-ranked admitted skill would outscore the selection.

        They are derived from this request alone, so they cannot disagree with it, and they
        are advisory: the selection never changes.
        """

        decision = self.subrep_decision
        weights = {item.objective_id: item.weight for item in self.objective_weights}
        terms = {
            skill.skill_id: SkillTerms(
                skill.skill_id, skill.delta_r, skill.objective_deltas, skill.weight_region_type
            )
            for skill in self.admitted_skills
        }
        conditions = (
            {}
            if decision.abstain
            else alternative_conditions(
                weights,
                terms[decision.selected_skill_id],
                [item for key, item in terms.items() if key != decision.selected_skill_id],
            )
        )
        return {
            "instruction": (
                "Advisory only: the SubRep selection is unchanged. Each condition changes "
                "one objective weight and rescales the other weights in proportion, with the "
                "risk budget, exclusions and certificates unchanged. At threshold_weight the "
                "two scores are equal."
            ),
            "compared_with": decision.selected_skill_id,
            "skills": {
                skill_id: {"conditions": found} for skill_id, found in sorted(conditions.items())
            },
        }

    def valid_evidence_refs(self) -> set[str]:
        """Return every path OmegaClaw may cite: each value and each section holding them.

        Sections count too, so an explanation can cite a whole list such as
        objective_order, or an empty one such as admitted_skills in an abstention.
        """

        payload = self.to_dict()
        references: set[str] = set()

        def visit(value: Any, prefix: str) -> None:
            references.add(prefix)
            if isinstance(value, Mapping):
                for key, child in value.items():
                    visit(child, f"{prefix}.{key}")
            elif isinstance(value, (list, tuple)):
                for index, child in enumerate(value):
                    visit(child, f"{prefix}.{index}")

        for root in (
            "subrep_decision",
            "task_context",
            "objective_order",
            "risk_budget",
            "admitted_skills",
            "exclusions",
            "explanation_evidence",
            "audit_only_certificate_evidence",
            "certified_alternatives",
            "context",
            "evidence_label",
        ):
            visit(payload[root], root)
        return references


@dataclass(frozen=True)
class AdvisoryConcern:
    """A non-binding, evidence-grounded concern about the SubRep decision."""

    code: str
    message: str
    evidence_refs: tuple[str, ...]

    def __post_init__(self) -> None:
        code = _non_empty(self.code, "advisory concern code").upper()
        if code not in VALID_ADVISORY_CONCERN_CODES:
            raise ValueError(
                f"advisory concern code must be one of {VALID_ADVISORY_CONCERN_CODES}"
            )
        object.__setattr__(self, "code", code)
        object.__setattr__(self, "message", _non_empty(self.message, "advisory concern message"))
        # A string would be read one character at a time, giving a misleading error.
        if not isinstance(self.evidence_refs, (list, tuple)):
            raise ValueError("advisory concern evidence_refs must be an array")
        refs = tuple(
            canonical_evidence_ref(_non_empty(item, "advisory evidence reference"))
            for item in self.evidence_refs
        )
        if not refs:
            raise ValueError("advisory concerns require at least one evidence reference")
        if len(refs) != len(set(refs)):
            raise ValueError("advisory evidence references must not contain duplicates")
        object.__setattr__(self, "evidence_refs", refs)


@dataclass(frozen=True)
class OmegaRecommendationResponse:
    """Structured explanation response expected from OmegaClaw."""

    request_id: str
    selected_skill_id: str | None
    abstain: bool
    explanation: str
    selection_basis: str
    evidence_refs: tuple[str, ...]
    advisory_concerns: tuple[AdvisoryConcern, ...] = ()
    mode: str = INTEGRATION_MODE
    schema_version: str = RESPONSE_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OmegaRecommendationResponse":
        required = {
            "schema_version",
            "request_id",
            "selected_skill_id",
            "abstain",
            "selection_basis",
            "explanation",
            "evidence_refs",
            "advisory_concerns",
            "mode",
        }
        missing = required.difference(payload)
        if missing:
            raise ValueError(f"response is missing required fields: {sorted(missing)}")
        unexpected = set(payload).difference(required)
        if unexpected:
            raise ValueError(f"response contains unexpected fields: {sorted(unexpected)}")
        refs = payload["evidence_refs"]
        if not isinstance(refs, (list, tuple)):
            raise ValueError("evidence_refs must be an array")
        concerns_payload = payload["advisory_concerns"]
        if not isinstance(concerns_payload, (list, tuple)):
            raise ValueError("advisory_concerns must be an array")
        if not all(isinstance(item, (Mapping, AdvisoryConcern)) for item in concerns_payload):
            raise ValueError("advisory_concerns items must be objects")
        concerns = tuple(
            item if isinstance(item, AdvisoryConcern) else AdvisoryConcern(**item)
            for item in concerns_payload
        )
        return cls(
            schema_version=payload["schema_version"],
            request_id=payload["request_id"],
            selected_skill_id=payload["selected_skill_id"],
            abstain=payload["abstain"],
            selection_basis=payload["selection_basis"],
            explanation=payload["explanation"],
            evidence_refs=tuple(refs),
            advisory_concerns=concerns,
            mode=payload["mode"],
        )

    def __post_init__(self) -> None:
        if self.schema_version != RESPONSE_SCHEMA_VERSION:
            raise ValueError(f"unsupported response schema_version: {self.schema_version}")
        object.__setattr__(self, "request_id", _non_empty(self.request_id, "request_id"))
        if not isinstance(self.abstain, bool):
            raise ValueError("abstain must be bool")
        if self.selection_basis != SELECTION_BASIS:
            raise ValueError(f"selection_basis must be {SELECTION_BASIS!r}")
        if self.mode != INTEGRATION_MODE:
            raise ValueError(f"mode must be {INTEGRATION_MODE!r}")
        explanation = _non_empty(self.explanation, "explanation")
        if len(explanation) > MAX_EXPLANATION_CHARS:
            raise ValueError(f"explanation must be at most {MAX_EXPLANATION_CHARS} characters")
        object.__setattr__(self, "explanation", explanation)

        if self.abstain:
            if self.selected_skill_id is not None:
                raise ValueError("selected_skill_id must be null when abstain is true")
        else:
            object.__setattr__(
                self,
                "selected_skill_id",
                _non_empty(self.selected_skill_id, "selected_skill_id"),
            )

        refs = tuple(
            canonical_evidence_ref(_non_empty(item, "evidence_refs item"))
            for item in self.evidence_refs
        )
        if not refs:
            raise ValueError("evidence_refs must not be empty")
        if len(refs) != len(set(refs)):
            raise ValueError("evidence_refs must not contain duplicates")
        object.__setattr__(self, "evidence_refs", refs)
        concerns = tuple(self.advisory_concerns)
        if not all(isinstance(item, AdvisoryConcern) for item in concerns):
            raise ValueError("advisory_concerns must contain AdvisoryConcern values")
        object.__setattr__(self, "advisory_concerns", concerns)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


FORMAT_FINDING = "format"
FACTUAL_FINDING = "factual"
VALID_FINDING_CATEGORIES = {FORMAT_FINDING, FACTUAL_FINDING}


@dataclass(frozen=True)
class Finding:
    """One reason an Omega response fails the contract or misstates the evidence.

    ``format`` findings concern the response shape and citations; ``factual``
    findings concern whether what the response says matches the request.
    """

    code: str
    category: str
    message: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", _non_empty(self.code, "finding code").upper())
        if self.category not in VALID_FINDING_CATEGORIES:
            raise ValueError(f"finding category must be one of {VALID_FINDING_CATEGORIES}")
        object.__setattr__(self, "message", _non_empty(self.message, "finding message"))

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class RecommendationOutcome:
    """Adapter outcome; it never represents skill execution.

    SubRep's decision is always present, whatever happened to the explanation: ``status``
    says only whether an explanation was accepted. ``explanation_available`` states it
    directly, so a caller never has to infer it from ``explanation`` being None.
    """

    request_id: str
    status: str
    selected_skill_id: str | None = None
    explanation: str | None = None
    error: str | None = None
    raw_response: str | None = field(default=None, repr=False)
    response: Mapping[str, Any] | None = None
    attempts: tuple[Mapping[str, Any], ...] = ()
    abstain: bool | None = None
    subrep_decision: Mapping[str, Any] | None = None
    explanation_available: bool = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", _non_empty(self.request_id, "request_id"))
        if self.status not in VALID_OUTCOME_STATUSES:
            raise ValueError(f"status must be one of {VALID_OUTCOME_STATUSES}")
        available = self.status in EXPLAINED_OUTCOME_STATUSES
        if available != (self.explanation is not None):
            raise ValueError(
                f"a {self.status!r} outcome must "
                + ("carry an explanation" if available else "not carry an explanation")
            )
        object.__setattr__(self, "explanation_available", available)
        attempts = tuple(dict(item) for item in self.attempts)
        _json_safe(attempts, "attempts")
        object.__setattr__(self, "attempts", attempts)
        if self.subrep_decision is not None:
            decision = dict(self.subrep_decision)
            _json_safe(decision, "subrep_decision")
            object.__setattr__(self, "subrep_decision", decision)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
