"""
Certificate schema for SubRep admission records.

This module defines the validated data contract used before serializing
certificates into MeTTA-shaped expressions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Any

_VALID_GATE_TYPES = {"CDS", "PDS", "CVAR"}
_VALID_WEIGHT_REGION_TYPES = {"FULL_SIMPLEX", "MDN_WX"}
_MDN_AUDIT_FIELDS = (
    "certification_context",
    "mdn_alpha",
    "wx_support_directions",
    "wx_support_values",
)
_EVIDENCE_FIELDS = (
    "context_id",
    "n_rollouts",
    "rollout_seeds",
    "confidence_level",
    "lower_bound",
    "return_scale",
    "evidence_ref",
)
_CVAR_FIELDS = (
    "cvar_level",
    "cvar_value",
    "cvar_seed",
    "cvar_weight_samples",
    "cvar_outcomes",
)

@dataclass(frozen=True)
class Certificate:
    """
    Validated certificate record for an admitted skill.

    The schema groups:
    - identity fields (`skill_id`, `gate_type`)
    - certification metrics (`delta_r`, `delta_n`, `admission_margin`, `epsilon`)
    - auditability fields (`timestamp`, `seed`, `gamma`, `baseline_id`)
    - metadata (`environment`, `episode_length`, `version`)
    """

    skill_id: str
    gate_type: str
    delta_r: float
    delta_n: tuple[float, ...]
    admission_margin: float
    epsilon: float
    timestamp: str
    seed: int
    gamma: float
    baseline_id: str
    environment: str
    episode_length: int
    version: str
    weight_region_type: str = "FULL_SIMPLEX"
    certification_context: tuple[float, ...] | None = None
    mdn_alpha: tuple[float, ...] | None = None
    wx_support_directions: tuple[tuple[float, ...], ...] | None = None
    wx_support_values: tuple[float, ...] | None = None
    # Optional schema identity fields for cross-domain rejection.
    # None means "schema unknown" (legacy artifact) — always accepted.
    domain_id: str | None = None
    motive_schema_version: str | None = None
    motive_names: tuple[str, ...] | None = None
    # Optional estimation evidence: which context the deltas were measured in,
    # how many paired rollouts back them, and the confidence bound the gate
    # used. None for certificates issued from point estimates alone.
    context_id: str | None = None
    n_rollouts: int | None = None
    rollout_seeds: tuple[int, ...] | None = None
    confidence_level: float | None = None
    lower_bound: float | None = None
    return_scale: float | None = None
    evidence_ref: str | None = None
    # PDS-CVaR evidence (gate_type "CVAR" only): the tail level, the CVaR
    # value, the weight-sampling seed and sample count, and the paired
    # outcomes as rows (delta_r, delta_n_1..M), so a library can recompute
    # the value from the certificate alone. The schema checks that they are
    # consistent, not that they match a gate's policy (tail level, minimum
    # rollouts); like a PDS epsilon, that is the producer's responsibility.
    cvar_level: float | None = None
    cvar_value: float | None = None
    cvar_seed: int | None = None
    cvar_weight_samples: int | None = None
    cvar_outcomes: tuple[tuple[float, ...], ...] | None = None

    def __post_init__(self) -> None:
        # Normalize gate labels once so downstream query logic is consistent.
        gate_type = self.gate_type.strip().upper()
        object.__setattr__(self, "gate_type", gate_type)
        weight_region_type = self.weight_region_type.strip().upper()
        object.__setattr__(self, "weight_region_type", weight_region_type)

        # Required identity/context strings.
        self._validate_non_empty_string("skill_id", self.skill_id)
        self._validate_non_empty_string("baseline_id", self.baseline_id)
        self._validate_non_empty_string("environment", self.environment)
        self._validate_non_empty_string("version", self.version)

        if gate_type not in _VALID_GATE_TYPES:
            raise ValueError(f"gate_type must be one of {_VALID_GATE_TYPES}, got {self.gate_type!r}")
        if weight_region_type not in _VALID_WEIGHT_REGION_TYPES:
            raise ValueError(
                f"weight_region_type must be one of {_VALID_WEIGHT_REGION_TYPES}, "
                f"got {self.weight_region_type!r}"
            )

        # The motive vector length M defines this certificate's objective count.
        # M = 2 ([Safety, Fuel]) is the shipping configuration, but the schema
        # is length-generic so certification works at any M >= 2.
        dn = tuple(float(v) for v in self.delta_n)
        if len(dn) < 2:
            raise ValueError(f"delta_n must have length >= 2, got {len(dn)}")
        if not all(isfinite(v) for v in dn):
            raise ValueError(f"delta_n must contain only finite values, got {dn}")
        object.__setattr__(self, "delta_n", dn)

        # Validate optional schema identity fields.
        if self.domain_id is not None:
            if not isinstance(self.domain_id, str) or not self.domain_id.strip():
                raise ValueError("domain_id must be a non-empty string when provided")
        if self.motive_schema_version is not None:
            if not isinstance(self.motive_schema_version, str) or not self.motive_schema_version.strip():
                raise ValueError("motive_schema_version must be a non-empty string when provided")
        if self.motive_names is not None:
            names = tuple(self.motive_names)
            object.__setattr__(self, "motive_names", names)
            if len(names) == 0:
                raise ValueError("motive_names must be non-empty when provided")
            if len(names) != len(dn):
                raise ValueError(
                    f"motive_names length ({len(names)}) must match "
                    f"delta_n length ({len(dn)}) when provided"
                )
            seen: set[str] = set()
            for name in names:
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"Every motive name must be a non-empty string, got {name!r}")
                if name in seen:
                    raise ValueError(f"Duplicate motive name in certificate: {name!r}")
                seen.add(name)

        # Schema identity must be all-or-none: either all three fields are
        # provided (fully-identified artifact) or all three are None (legacy).
        # Partial identity is uninterpretable and rejected at construction time.
        _schema_fields = (self.domain_id, self.motive_schema_version, self.motive_names)
        _schema_present = sum(f is not None for f in _schema_fields)
        if _schema_present not in (0, 3):
            raise ValueError(
                "Schema identity must be all-or-none: provide all of "
                "domain_id, motive_schema_version, and motive_names, or none of them. "
                f"Got {_schema_present}/3 fields set."
            )

        # Numeric invariants used by gate logic and reproducibility.
        self._validate_finite("delta_r", self.delta_r)
        self._validate_finite("admission_margin", self.admission_margin)
        self._validate_finite("epsilon", self.epsilon)
        self._validate_finite("gamma", self.gamma)

        if float(self.admission_margin) < 0.0:
            raise ValueError(f"admission_margin must be >= 0, got {self.admission_margin}")
        if float(self.epsilon) < 0.0:
            raise ValueError(f"epsilon must be >= 0, got {self.epsilon}")
        if not (0.0 <= float(self.gamma) <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}")

        # Keep timestamps parseable for audit and replay tooling.
        self._validate_iso_timestamp(self.timestamp)

        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError(f"seed must be an int, got {type(self.seed).__name__}")
        if not isinstance(self.episode_length, int) or isinstance(self.episode_length, bool):
            raise ValueError(
                f"episode_length must be an int, got {type(self.episode_length).__name__}"
            )
        if self.episode_length <= 0:
            raise ValueError(f"episode_length must be > 0, got {self.episode_length}")

        # CDS has no epsilon budget in this phase.
        if gate_type == "CDS" and float(self.epsilon) != 0.0:
            raise ValueError("CDS certificates must have epsilon == 0.0")

        if weight_region_type == "FULL_SIMPLEX":
            for field in _MDN_AUDIT_FIELDS:
                if getattr(self, field) is not None:
                    raise ValueError(f"FULL_SIMPLEX certificates must have {field} == None")
        else:
            validate_mdn_certificate(self)

        self._validate_evidence(gate_type)
        self._validate_cvar(gate_type)

    def _validate_cvar(self, gate_type: str) -> None:
        """A CVAR certificate must carry everything needed to replay its CVaR.

        It is admitted by the tail of its outcomes under the MDN's weight
        distribution, not by a confidence bound, so it needs MDN metadata and
        has no lower_bound. Other gates must not carry CVaR fields at all.
        """
        present = [getattr(self, field) is not None for field in _CVAR_FIELDS]
        if gate_type != "CVAR":
            if any(present):
                raise ValueError(f"{gate_type} certificates must not carry CVaR fields")
            return
        if not all(present):
            missing = [field for field, is_set in zip(_CVAR_FIELDS, present) if not is_set]
            raise ValueError(f"CVAR certificates require {missing}")
        if self.weight_region_type != "MDN_WX":
            raise ValueError("CVAR certificates need the MDN's weight distribution, so weight_region_type must be MDN_WX")
        if float(self.epsilon) != 0.0:
            raise ValueError("CVAR certificates must have epsilon == 0.0")
        if self.lower_bound is not None or self.confidence_level is not None:
            raise ValueError("CVAR certificates are admitted by their CVaR, so lower_bound and confidence_level must be None")
        self._validate_finite("cvar_level", self.cvar_level)
        if not 0.0 < float(self.cvar_level) <= 1.0:
            raise ValueError(f"cvar_level must be in (0, 1], got {self.cvar_level}")
        for field in ("cvar_seed", "cvar_weight_samples"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{field} must be an int, got {value!r}")
        if self.cvar_seed < 0:
            raise ValueError(f"cvar_seed must be non-negative, got {self.cvar_seed}")
        if self.cvar_weight_samples < 10:
            raise ValueError(f"cvar_weight_samples must be >= 10, got {self.cvar_weight_samples}")
        self._validate_finite("cvar_value", self.cvar_value)
        if float(self.cvar_value) < 0.0:
            raise ValueError(f"cvar_value must be >= 0 for an admitted option, got {self.cvar_value}")
        if float(self.admission_margin) != float(self.cvar_value):
            raise ValueError("admission_margin of a CVAR certificate must equal cvar_value")
        outcomes = _finite_matrix("cvar_outcomes", self.cvar_outcomes)
        num_objectives = len(self.delta_n)
        if len(outcomes[0]) != num_objectives + 1:
            raise ValueError(
                f"cvar_outcomes rows must be (delta_r, delta_n_1..{num_objectives}), "
                f"got width {len(outcomes[0])}"
            )
        if self.n_rollouts is not None and len(outcomes) != self.n_rollouts:
            raise ValueError(f"cvar_outcomes has {len(outcomes)} rows but n_rollouts is {self.n_rollouts}")
        means = [sum(row[i] for row in outcomes) / len(outcomes) for i in range(num_objectives + 1)]
        recorded = (float(self.delta_r), *self.delta_n)
        if any(abs(mean - value) > 1e-9 for mean, value in zip(means, recorded)):
            raise ValueError("delta_r and delta_n of a CVAR certificate must be the means of cvar_outcomes")
        object.__setattr__(self, "cvar_level", float(self.cvar_level))
        object.__setattr__(self, "cvar_value", float(self.cvar_value))
        object.__setattr__(self, "cvar_outcomes", outcomes)

    def _validate_evidence(self, gate_type: str) -> None:
        """Check the optional estimation evidence for internal consistency."""
        for field in ("context_id", "evidence_ref"):
            value = getattr(self, field)
            if value is not None:
                self._validate_non_empty_string(field, value)
        if self.n_rollouts is not None:
            if not isinstance(self.n_rollouts, int) or isinstance(self.n_rollouts, bool) or self.n_rollouts < 1:
                raise ValueError(f"n_rollouts must be a positive int, got {self.n_rollouts!r}")
        if self.rollout_seeds is not None:
            seeds = tuple(self.rollout_seeds)
            if not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
                raise ValueError("rollout_seeds must be a non-empty tuple of ints")
            object.__setattr__(self, "rollout_seeds", seeds)
        if self.confidence_level is not None:
            self._validate_finite("confidence_level", self.confidence_level)
            if not 0.0 < float(self.confidence_level) < 1.0:
                raise ValueError(f"confidence_level must be in (0, 1), got {self.confidence_level}")
        if self.return_scale is not None:
            self._validate_finite("return_scale", self.return_scale)
            if float(self.return_scale) <= 0.0:
                raise ValueError(f"return_scale must be > 0, got {self.return_scale}")
        if self.lower_bound is not None:
            self._validate_finite("lower_bound", self.lower_bound)
            if self.confidence_level is None or self.n_rollouts is None:
                raise ValueError("lower_bound requires confidence_level and n_rollouts")
            threshold = 0.0 if gate_type == "CDS" else -float(self.epsilon)
            if float(self.lower_bound) < threshold:
                raise ValueError(
                    f"lower_bound {self.lower_bound} does not satisfy the {gate_type} "
                    f"threshold {threshold}"
                )

    def to_dict(self) -> dict[str, Any]:
        """Convert certificate to a JSON/MeTTA serialization-ready dictionary."""
        d: dict[str, Any] = {
            "skill_id": self.skill_id,
            "gate_type": self.gate_type,
            "delta_r": float(self.delta_r),
            "delta_n": [float(v) for v in self.delta_n],
            "admission_margin": float(self.admission_margin),
            "epsilon": float(self.epsilon),
            "timestamp": self.timestamp,
            "seed": int(self.seed),
            "gamma": float(self.gamma),
            "baseline_id": self.baseline_id,
            "environment": self.environment,
            "episode_length": int(self.episode_length),
            "version": self.version,
            "weight_region_type": self.weight_region_type,
            "certification_context": _optional_vector_to_list(self.certification_context),
            "mdn_alpha": _optional_vector_to_list(self.mdn_alpha),
            "wx_support_directions": _optional_matrix_to_list(self.wx_support_directions),
            "wx_support_values": _optional_vector_to_list(self.wx_support_values),
            # Schema identity fields (None for artifacts that predate this field).
            "domain_id": self.domain_id,
            "motive_schema_version": self.motive_schema_version,
            "motive_names": list(self.motive_names) if self.motive_names is not None else None,
            "context_id": self.context_id,
            "n_rollouts": self.n_rollouts,
            "rollout_seeds": list(self.rollout_seeds) if self.rollout_seeds is not None else None,
            "confidence_level": _optional_float(self.confidence_level),
            "lower_bound": _optional_float(self.lower_bound),
            "return_scale": _optional_float(self.return_scale),
            "evidence_ref": self.evidence_ref,
        }
        # Only CVAR certificates carry these keys, so CDS and PDS records keep
        # their exact shape.
        if self.gate_type == "CVAR":
            d.update({
                "cvar_level": float(self.cvar_level),
                "cvar_value": float(self.cvar_value),
                "cvar_seed": int(self.cvar_seed),
                "cvar_weight_samples": int(self.cvar_weight_samples),
                "cvar_outcomes": _optional_matrix_to_list(self.cvar_outcomes),
            })
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Certificate":
        """
        Create a certificate from dictionary input via constructor validation.

        Schema identity fields (domain_id, motive_schema_version, motive_names)
        default to None when absent so older serialized artifacts load cleanly.
        """
        data = dict(data)
        data.setdefault("weight_region_type", "FULL_SIMPLEX")
        data.setdefault("certification_context", None)
        data.setdefault("mdn_alpha", None)
        data.setdefault("wx_support_directions", None)
        data.setdefault("wx_support_values", None)
        # Schema identity defaults — absent in artifacts serialized before this field was added.
        data.setdefault("domain_id", None)
        data.setdefault("motive_schema_version", None)
        raw_names = data.get("motive_names")
        if raw_names is not None:
            data["motive_names"] = tuple(str(n) for n in raw_names)
        else:
            data["motive_names"] = None
        for field in _EVIDENCE_FIELDS + _CVAR_FIELDS:
            data.setdefault(field, None)
        if data["cvar_outcomes"] is not None:
            data["cvar_outcomes"] = tuple(tuple(row) for row in data["cvar_outcomes"])
        # MeTTa vectors, and some Hyperon versions, return integers as floats;
        # restore whole numbers to int and leave anything else for the
        # constructor to reject.
        if data["rollout_seeds"] is not None:
            data["rollout_seeds"] = tuple(_whole_to_int(s) for s in data["rollout_seeds"])
        for field in ("seed", "episode_length", "n_rollouts", "cvar_seed", "cvar_weight_samples"):
            data[field] = _whole_to_int(data.get(field))
        return cls(**data)

    @staticmethod
    def _validate_non_empty_string(field: str, value: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")

    @staticmethod
    def _validate_finite(field: str, value: float) -> None:
        numeric = float(value)
        if not isfinite(numeric):
            raise ValueError(f"{field} must be finite, got {value}")

    @staticmethod
    def _validate_iso_timestamp(value: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("timestamp must be a non-empty ISO string")
        try:
            datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"timestamp must be ISO-8601, got {value!r}") from exc


def is_mdn_certificate(cert: Certificate) -> bool:
    """Return True when a certificate was issued under contextual MDN W_x."""
    return cert.weight_region_type == "MDN_WX"


def validate_mdn_certificate(cert: Certificate) -> None:
    """Validate required MDN W_x audit metadata on a certificate."""
    if cert.weight_region_type != "MDN_WX":
        return

    context = _finite_vector(
        "certification_context",
        cert.certification_context,
        positive=False,
        non_negative=False,
    )
    alpha = _finite_vector(
        "mdn_alpha",
        cert.mdn_alpha,
        positive=True,
        non_negative=False,
    )
    directions = _finite_matrix("wx_support_directions", cert.wx_support_directions)
    values = _finite_vector(
        "wx_support_values",
        cert.wx_support_values,
        positive=False,
        non_negative=True,
    )

    if len(values) != len(directions):
        raise ValueError(
            "wx_support_values must have the same number of items as "
            "wx_support_directions rows"
        )

    # Every MDN_WX vector describes the same objective space, so all lengths
    # must agree with M inferred from delta_n.
    num_objectives = len(cert.delta_n)
    if len(values) != num_objectives:
        raise ValueError(
            f"wx_support_values must have length M={num_objectives} to match "
            f"delta_n, got {len(values)}"
        )
    if len(alpha) != num_objectives:
        raise ValueError(
            f"mdn_alpha must have length M={num_objectives} to match delta_n, "
            f"got {len(alpha)}"
        )
    if any(len(row) != num_objectives for row in directions):
        raise ValueError(
            f"wx_support_directions must be square with shape "
            f"({num_objectives}, {num_objectives}), got "
            f"({len(directions)}, {len(directions[0])})"
        )

    # W_x = { w in simplex : w_i <= s_i } is non-empty if and only if every
    # s_i lies in [0, 1] and sum(s) >= 1. Enforcing it at construction means an
    # empty region can never be certified in the first place.
    if any(v > 1.0 for v in values):
        raise ValueError(
            f"wx_support_values must satisfy s_i <= 1, got {list(values)}"
        )
    if sum(values) < 1.0 - 1e-9:
        raise ValueError(
            f"wx_support_values must satisfy sum(s) >= 1 (otherwise W_x is "
            f"empty), got sum={sum(values):.6f} from {list(values)}"
        )

    object.__setattr__(cert, "certification_context", context)
    object.__setattr__(cert, "mdn_alpha", alpha)
    object.__setattr__(cert, "wx_support_directions", directions)
    object.__setattr__(cert, "wx_support_values", values)


def _finite_vector(
    field: str,
    value: Any,
    *,
    positive: bool,
    non_negative: bool,
) -> tuple[float, ...]:
    if value is None:
        raise ValueError(f"MDN_WX certificates must have non-None {field}")
    try:
        vector = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite non-empty vector") from exc
    if not vector:
        raise ValueError(f"{field} must be non-empty")
    if not all(isfinite(v) for v in vector):
        raise ValueError(f"{field} must contain only finite values")
    if positive and any(v <= 0.0 for v in vector):
        raise ValueError(f"{field} must contain only positive values")
    if non_negative and any(v < 0.0 for v in vector):
        raise ValueError(f"{field} must contain only non-negative values")
    return vector


def _finite_matrix(field: str, value: Any) -> tuple[tuple[float, ...], ...]:
    if value is None:
        raise ValueError(f"MDN_WX certificates must have non-None {field}")
    try:
        rows = tuple(tuple(float(item) for item in row) for row in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite two-dimensional matrix") from exc
    if not rows:
        raise ValueError(f"{field} must have at least one row")
    row_width = len(rows[0])
    if row_width == 0:
        raise ValueError(f"{field} rows must be non-empty")
    for row in rows:
        if len(row) != row_width:
            raise ValueError(f"{field} rows must all have the same length")
        if not all(isfinite(v) for v in row):
            raise ValueError(f"{field} must contain only finite values")
    return rows


def _optional_float(value: float | None) -> float | None:
    return None if value is None else float(value)


def _whole_to_int(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _optional_vector_to_list(value: tuple[float, ...] | None) -> list[float] | None:
    if value is None:
        return None
    return [float(v) for v in value]


def _optional_matrix_to_list(value: tuple[tuple[float, ...], ...] | None) -> list[list[float]] | None:
    if value is None:
        return None
    return [[float(v) for v in row] for row in value]
