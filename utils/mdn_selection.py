"""Stable MDN-side selection helpers for utility-driven MDN training."""

from __future__ import annotations

import numpy as np
import torch
from torch.distributions import Dirichlet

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


def robust_raw_score(raw_r, raw_n, support_values=None) -> float:
    """Score a raw option as ``raw_r + min_w w . raw_n`` over W_x.

    Both inputs are raw (not delta) outcomes. ``support_values=None`` means the
    full simplex, so the motive term is the minimum raw motive coordinate.
    This is the paper's Section 3.4 robust variant.
    """
    try:
        raw_r_arr = np.asarray(raw_r, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"raw_r must be a finite scalar, got {raw_r!r}") from exc
    if raw_r_arr.ndim != 0:
        raise ValueError(f"raw_r must be a finite scalar, got shape {raw_r_arr.shape}")
    if not np.isfinite(raw_r_arr):
        raise ValueError(f"raw_r must be finite, got {raw_r_arr.item()}")

    try:
        raw_n_arr = np.asarray(raw_n, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"raw_n must be a one-dimensional finite vector, got {raw_n!r}") from exc
    if raw_n_arr.ndim != 1:
        raise ValueError(f"raw_n must be one-dimensional, got shape {raw_n_arr.shape}")
    if raw_n_arr.size == 0:
        raise ValueError("raw_n must be non-empty")
    if not np.all(np.isfinite(raw_n_arr)):
        raise ValueError(f"raw_n must contain only finite values, got {raw_n_arr.tolist()}")

    if support_values is None:
        caps = np.ones(raw_n_arr.shape[0], dtype=np.float64)
    else:
        try:
            caps_arr = np.asarray(support_values, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"support_values must be a one-dimensional finite vector, got {support_values!r}"
            ) from exc
        if caps_arr.ndim != 1:
            raise ValueError(
                f"support_values must be one-dimensional, got shape {caps_arr.shape}"
            )
        if caps_arr.shape[0] != raw_n_arr.shape[0]:
            raise ValueError(
                f"support_values length {caps_arr.shape[0]} must match raw_n "
                f"length {raw_n_arr.shape[0]}"
            )
        if not np.all(np.isfinite(caps_arr)):
            raise ValueError(
                f"support_values must contain only finite values, got {caps_arr.tolist()}"
            )
        caps = caps_arr

    return float(raw_r_arr.item()) + worst_case_over_support_region(raw_n_arr, caps)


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
