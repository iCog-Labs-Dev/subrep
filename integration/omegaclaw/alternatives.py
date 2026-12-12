"""When a lower-ranked admitted skill would score higher than SubRep's selection.

SubRep computes these conditions so Omega can only cite them, never derive its own.
Each condition moves one objective weight along the simplex and rescales the other
weights in proportion, keeping their ratios:

    w(t)_k = t,   w(t)_j = (1 - t) * w_j / (1 - w_k)   for j != k,   t in [0, 1].

The path passes through the request weights at t = w_k. With score = delta_r + sum(w * delta),
the score difference between an alternative b and the selected skill a along the path is

    D(t) = (dr + R) + t * (dn_k - R),   R = sum_{j != k} w_j * dn_j / (1 - w_k),

where dr and dn are b's delta_r and deltas minus a's. D is linear, so b scores strictly
higher exactly above (slope > 0) or below (slope < 0) the turning point t* = -(dr + R) / slope.
At t* the two scores are equal and the lexicographic tie-breaker decides.

Only certificates valid on the whole simplex (FULL_SIMPLEX) are compared: an MDN_WX
certificate was checked for the request's region only, so SubRep cannot say the skill
stays admitted at other weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

# Below this slope the score gap does not change along the path, so there is no turning point.
TURNING_POINT_SLOPE_TOLERANCE = 1e-12
WHOLE_SIMPLEX_REGION = "FULL_SIMPLEX"
ABOVE = "ABOVE"
BELOW = "BELOW"


@dataclass(frozen=True)
class SkillTerms:
    """The parts of a skill's score that the conditions depend on."""

    skill_id: str
    delta_r: float
    objective_deltas: Mapping[str, float]
    weight_region_type: str


def alternative_conditions(
    weights: Mapping[str, float],
    selected: SkillTerms,
    alternatives: Sequence[SkillTerms],
) -> dict[str, list[dict[str, Any]]]:
    """Return, per alternative, the one-weight changes under which it would outscore ``selected``.

    An alternative with no such change, or whose certificate does not cover the whole
    simplex, is left out.
    """

    if not weights:
        raise ValueError("weights must not be empty")
    if selected.weight_region_type != WHOLE_SIMPLEX_REGION:
        return {}
    conditions: dict[str, list[dict[str, Any]]] = {}
    for alternative in alternatives:
        if alternative.skill_id == selected.skill_id:
            raise ValueError(f"alternative {alternative.skill_id!r} is the selected skill")
        if alternative.weight_region_type != WHOLE_SIMPLEX_REGION:
            continue
        found = [
            condition
            for objective_id in weights
            if (condition := _condition(weights, selected, alternative, objective_id)) is not None
        ]
        if found:
            conditions[alternative.skill_id] = found
    return conditions


def _condition(
    weights: Mapping[str, float],
    selected: SkillTerms,
    alternative: SkillTerms,
    objective_id: str,
) -> dict[str, Any] | None:
    current = float(weights[objective_id])
    rest = 1.0 - current
    if rest <= 0.0:
        return None  # every other weight is zero, so their ratios are undefined
    gap = {
        name: float(alternative.objective_deltas[name]) - float(selected.objective_deltas[name])
        for name in weights
    }
    reward_gap = float(alternative.delta_r) - float(selected.delta_r)
    others = sum(float(weights[name]) * gap[name] for name in weights if name != objective_id) / rest
    slope = gap[objective_id] - others
    if abs(slope) <= TURNING_POINT_SLOPE_TOLERANCE:
        return None
    threshold = -(reward_gap + others) / slope
    if slope > 0.0 and threshold < 1.0:
        direction = ABOVE
    elif slope < 0.0 and threshold > 0.0:
        direction = BELOW
    else:
        return None
    threshold = min(max(threshold, 0.0), 1.0)
    return {
        "objective_id": objective_id,
        "direction": direction,
        "current_weight": current,
        "threshold_weight": threshold,
        "weights_at_threshold": {
            name: threshold if name == objective_id else (1.0 - threshold) * float(weights[name]) / rest
            for name in weights
        },
    }
