"""Stable MDN-side selection helpers for utility-driven MDN training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.distributions import Dirichlet

from utils.cone_utils import validate_simplex_weights
from utils.mdn_contracts import CandidateSkillRecord
from utils.support_geometry import worst_case_over_support_region


def alpha_to_mean_weights(alpha: np.ndarray) -> np.ndarray:
    """Convert strictly positive Dirichlet parameters to simplex mean weights."""
    alpha = np.asarray(alpha, dtype=np.float32)
    if alpha.ndim not in (1, 2):
        raise ValueError(f"alpha must have shape (K,) or (N, K), got {alpha.shape}")
    if alpha.shape[-1] == 0:
        raise ValueError("alpha must have a non-zero objective dimension")
    if not np.all(np.isfinite(alpha)):
        raise ValueError("alpha must contain only finite values")
    if np.any(alpha <= 0.0):
        raise ValueError("alpha must be strictly positive")

    totals = np.sum(alpha, axis=-1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("alpha sums must be strictly positive")
    return alpha / totals


def sample_dirichlet_weights(alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample simplex weights and their log-probability from Dirichlet(alpha)."""
    if alpha.ndim not in (1, 2):
        raise ValueError(f"alpha must have shape (K,) or (N, K), got {tuple(alpha.shape)}")
    if alpha.shape[-1] == 0:
        raise ValueError("alpha must have a non-zero objective dimension")
    if not torch.isfinite(alpha).all():
        raise ValueError("alpha must contain only finite values")
    if torch.any(alpha <= 0):
        raise ValueError("alpha must be strictly positive")

    distribution = Dirichlet(alpha)
    weights = distribution.rsample()
    log_prob = distribution.log_prob(weights)
    return weights, log_prob


def score_candidate(candidate: CandidateSkillRecord, weights: np.ndarray) -> float:
    """Score a certified candidate using delta_r + w^T delta_n."""
    if not isinstance(candidate, CandidateSkillRecord):
        raise ValueError(f"candidate must be CandidateSkillRecord, got {type(candidate).__name__}")
    if not candidate.is_certified:
        raise ValueError(f"candidate {candidate.skill_id!r} is not certified and cannot be scored")

    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    # Length is checked against the candidate's own objective count rather than
    # pinned to 2, matching softmax_selection_probabilities below and the
    # generalized W_x solver. A mismatch is still an error -- np.dot would
    # otherwise broadcast or raise less clearly.
    delta_n = np.asarray(candidate.delta_n, dtype=np.float64)
    if weights.shape[0] < 2:
        raise ValueError(f"weights must have length >= 2, got {weights.shape}")
    if weights.shape[0] != delta_n.shape[0]:
        raise ValueError(
            f"weights length {weights.shape[0]} must match candidate delta_n "
            f"length {delta_n.shape[0]}"
        )
    if not np.all(np.isfinite(weights)):
        raise ValueError("weights must contain only finite values")

    return float(candidate.delta_r + float(np.dot(weights, delta_n)))


def select_best_candidate(candidates: tuple[CandidateSkillRecord, ...] | list[CandidateSkillRecord], weights: np.ndarray) -> tuple[str, float]:
    """Select the highest-scoring certified candidate for the provided weights."""
    certified_candidates = [candidate for candidate in candidates if candidate.is_certified]
    if not certified_candidates:
        raise ValueError("No certified candidates available for selection")

    best_candidate = certified_candidates[0]
    best_score = score_candidate(best_candidate, weights)
    for candidate in certified_candidates[1:]:
        candidate_score = score_candidate(candidate, weights)
        if candidate_score > best_score or (
            candidate_score == best_score and candidate.skill_id < best_candidate.skill_id
        ):
            best_candidate = candidate
            best_score = candidate_score

    return best_candidate.skill_id, best_score


def softmax_selection_probabilities(
    candidates: tuple[CandidateSkillRecord, ...] | list[CandidateSkillRecord],
    weights: np.ndarray,
) -> dict[str, float]:
    """Compute softmax selection probability over certified candidates.
    """
    certified = [c for c in candidates if c.is_certified]
    if not certified:
        raise ValueError("softmax_selection_probabilities requires at least one certified candidate")

    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(weights)):
        raise ValueError("weights must contain only finite values")

    scores = np.array(
        [float(c.delta_r) + float(np.dot(weights, np.asarray(c.delta_n, dtype=np.float64))) for c in certified],
        dtype=np.float64,
    )
    scores -= np.max(scores)
    exp_scores = np.exp(scores)
    probs = exp_scores / np.sum(exp_scores)
    return {c.skill_id: float(p) for c, p in zip(certified, probs)}


# --------------------------------------------------------------------------
# Optional robust selection: S_robust(o | x) = r_hat + min_{w in W(x)} w . n_hat
#
# Everything below is additive. The mean-scoring functions above are unchanged
# and remain the default selection method.
# --------------------------------------------------------------------------


class NoEligibleSkillError(ValueError):
    """No certified skill is eligible for the current decision."""


class MissingEstimatesError(ValueError):
    """Robust scoring needs raw estimates that a candidate record does not carry."""


@dataclass(frozen=True)
class PriorityRegion:
    """Fixed priority region W = { w in simplex : w_i <= s_i }.

    ``reference_weights`` is the single priority vector mean selection uses for
    the same decision; it defaults to s / sum(s), which lies inside W.
    """

    support_values: tuple[float, ...]
    reference_weights: tuple[float, ...] | None = None
    name: str = ""

    def __post_init__(self) -> None:
        support = np.asarray(self.support_values, dtype=np.float64).reshape(-1)
        if support.size < 2:
            raise ValueError(f"support_values must have length >= 2, got {support.size}")
        # Validates finiteness, 0 <= s_i <= 1 and sum(s) >= 1 (non-empty region).
        worst_case_over_support_region(np.zeros(support.size), support)

        if self.reference_weights is None:
            reference = support / np.sum(support)
        else:
            reference = np.asarray(self.reference_weights, dtype=np.float64).reshape(-1)
            if reference.size != support.size:
                raise ValueError("reference_weights length must match support_values length")
            if not validate_simplex_weights(reference):
                raise ValueError("reference_weights must be a valid simplex vector")
            if np.any(reference > support + 1e-9):
                raise ValueError("reference_weights must lie inside the region")
        object.__setattr__(self, "support_values", tuple(float(v) for v in support))
        object.__setattr__(self, "reference_weights", tuple(float(v) for v in reference))

    @classmethod
    def from_weight_interval(cls, low: float, high: float, name: str = "") -> "PriorityRegion":
        """Two-objective region where the weight on objective 0 lies in [low, high]."""
        low, high = float(low), float(high)
        if not (0.0 <= low <= high <= 1.0):
            raise ValueError(f"weight interval must satisfy 0 <= low <= high <= 1, got [{low}, {high}]")
        mid = 0.5 * (low + high)
        return cls(
            support_values=(high, 1.0 - low),
            reference_weights=(mid, 1.0 - mid),
            name=name or f"w0[{low:g},{high:g}]",
        )


def _region_vector(support_values) -> np.ndarray:
    return np.asarray(support_values, dtype=np.float64).reshape(-1)


def score_candidate_robust(candidate: CandidateSkillRecord, support_values) -> float:
    """Score a certified candidate with r_hat + min_{w in W} w . n_hat.

    Uses the candidate's raw outcome estimates, not baseline improvements.
    """
    if not isinstance(candidate, CandidateSkillRecord):
        raise ValueError(f"candidate must be CandidateSkillRecord, got {type(candidate).__name__}")
    if not candidate.is_certified:
        raise ValueError(f"candidate {candidate.skill_id!r} is not certified and cannot be scored")
    if candidate.estimated_payoff is None or candidate.estimated_motives is None:
        raise MissingEstimatesError(
            f"candidate {candidate.skill_id!r} has no raw outcome estimates "
            "(estimated_payoff / estimated_motives); robust selection requires them"
        )

    support = _region_vector(support_values)
    n_hat = np.asarray(candidate.estimated_motives, dtype=np.float64)
    if support.size != n_hat.size:
        raise ValueError(
            f"support_values length {support.size} must match candidate "
            f"{candidate.skill_id!r} estimated_motives length {n_hat.size}"
        )
    return float(candidate.estimated_payoff + worst_case_over_support_region(n_hat, support))


def region_admission_margin(candidate: CandidateSkillRecord, support_values) -> float:
    """Exact gate margin  delta_r + min_{w in W} w . delta_n + epsilon  over a region.

    Non-negative means the candidate passes the existing CDS/PDS condition for
    that region (epsilon is 0 for CDS), so mean-weight membership alone never
    qualifies a skill.
    """
    support = _region_vector(support_values)
    delta_n = np.asarray(candidate.delta_n, dtype=np.float64)
    if support.size != delta_n.size:
        raise ValueError(
            f"support_values length {support.size} must match candidate "
            f"{candidate.skill_id!r} delta_n length {delta_n.size}"
        )
    epsilon = 0.0 if candidate.epsilon is None else float(candidate.epsilon)
    return float(candidate.delta_r + worst_case_over_support_region(delta_n, support) + epsilon)


def partition_by_region_eligibility(
    candidates: tuple[CandidateSkillRecord, ...] | list[CandidateSkillRecord],
    support_values,
) -> tuple[list[CandidateSkillRecord], dict[str, str]]:
    """Split candidates into those eligible over one shared region and rejection reasons."""
    eligible: list[CandidateSkillRecord] = []
    rejected: dict[str, str] = {}
    for candidate in candidates:
        if not candidate.is_certified:
            rejected[candidate.skill_id] = "not_certified"
        elif region_admission_margin(candidate, support_values) < 0.0:
            rejected[candidate.skill_id] = "fails_region_check"
        else:
            eligible.append(candidate)
    return eligible, rejected


def select_best_candidate_robust(
    candidates: tuple[CandidateSkillRecord, ...] | list[CandidateSkillRecord],
    support_values,
) -> tuple[str, float]:
    """Select the certified candidate with the best worst-case score over one region.

    Ties break on the lexically smaller skill_id, as in mean selection.
    """
    certified = [candidate for candidate in candidates if candidate.is_certified]
    if not certified:
        raise NoEligibleSkillError("No certified candidates available for selection")
    missing = sorted(
        c.skill_id for c in certified if c.estimated_payoff is None or c.estimated_motives is None
    )
    if missing:
        raise MissingEstimatesError(
            f"robust selection requires raw outcome estimates; missing for: {missing}"
        )

    best_candidate = certified[0]
    best_score = score_candidate_robust(best_candidate, support_values)
    for candidate in certified[1:]:
        score = score_candidate_robust(candidate, support_values)
        if score > best_score or (score == best_score and candidate.skill_id < best_candidate.skill_id):
            best_candidate = candidate
            best_score = score
    return best_candidate.skill_id, best_score
