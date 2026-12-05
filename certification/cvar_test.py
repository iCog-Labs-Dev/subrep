"""Distribution-aware CVaR certification gate using MDN Dirichlet output."""

from __future__ import annotations

import numpy as np
import torch
from torch.distributions import Dirichlet

from .gate import AdmissionGate, Scalar


class CVaRGate(AdmissionGate):
    """PDS-CVaR admission gate.

    A skill is admitted if the CVaR of `delta_r + w^T delta_n` over
    `w ~ Dirichlet(mdn_alpha)` is non-negative at the configured confidence level.
    With a ``seed`` the weight samples, and so every decision, can be replayed;
    the global torch random state is left untouched.
    """

    def __init__(self, confidence: float = 0.1, n_samples: int = 1000, seed: int | None = None) -> None:
        if not (0.0 < confidence <= 1.0):
            raise ValueError(f"confidence must be in (0, 1], got {confidence}")
        if n_samples < 10:
            raise ValueError(f"n_samples must be >= 10 for stable CVaR, got {n_samples}")
        self.confidence = float(confidence)
        self.n_samples = int(n_samples)
        self.seed = seed

    def admit(self, delta_r: Scalar, delta_n: np.ndarray, mdn_alpha: np.ndarray) -> bool:
        self.validate_inputs(delta_r, delta_n)
        cvar = self.get_cvar(delta_r, delta_n, mdn_alpha)
        return cvar >= 0.0

    def get_gate_type(self) -> str:
        return "CVaR"

    def get_cvar(self, delta_r: Scalar, delta_n: np.ndarray, mdn_alpha: np.ndarray) -> float:
        delta_r = float(delta_r)
        delta_n = np.asarray(delta_n, dtype=np.float32).reshape(-1)
        mdn_alpha = np.asarray(mdn_alpha, dtype=np.float32).reshape(-1)

        if len(delta_n) != len(mdn_alpha):
            raise ValueError(
                f"delta_n length {len(delta_n)} must match mdn_alpha length {len(mdn_alpha)}"
            )
        if np.any(mdn_alpha <= 0.0):
            raise ValueError("mdn_alpha must be strictly positive")
        if not np.all(np.isfinite(mdn_alpha)):
            raise ValueError("mdn_alpha must contain only finite values")

        alpha_tensor = torch.tensor(mdn_alpha, dtype=torch.float32)
        with torch.no_grad(), torch.random.fork_rng(devices=[], enabled=self.seed is not None):
            if self.seed is not None:
                torch.manual_seed(self.seed)
            weight_samples = Dirichlet(alpha_tensor).sample((self.n_samples,)).cpu().numpy()

        values = delta_r + weight_samples @ delta_n
        var_threshold = np.quantile(values, self.confidence)
        tail_values = values[values <= var_threshold]
        if len(tail_values) == 0:
            return float(np.min(values))
        return float(np.mean(tail_values))


def outcome_cvar(
    outcomes: np.ndarray,
    mdn_alpha: np.ndarray,
    level: float,
    n_weight_samples: int,
    seed: int,
) -> float:
    """PDS-CVaR over paired outcomes and the MDN's weight distribution.

    The paper's Definition 3 asks for CVaR_level(delta_r + w^T delta_n) >= 0 with
    w ~ D_x. The risk is over the rollout outcomes as well as the weights, so a
    rare bad outcome lowers the tail even when the mean deltas look safe;
    ``CVaRGate`` above scores mean deltas only. Each row of ``outcomes`` is
    (delta_r, delta_n_1, ..., delta_n_M) for one paired rollout, and every row
    is scored under every weight sample. The seed makes the value replayable,
    so a skill library can recompute it from the certificate alone.
    """
    rows = np.asarray(outcomes, dtype=np.float64)
    alpha = np.asarray(mdn_alpha, dtype=np.float64).reshape(-1)
    if rows.ndim != 2 or rows.shape[0] < 1 or rows.shape[1] != alpha.size + 1:
        raise ValueError(f"outcomes must have shape (n, {alpha.size + 1}), got {rows.shape}")
    if not np.all(np.isfinite(rows)):
        raise ValueError("outcomes must contain only finite values")
    if not np.all(np.isfinite(alpha)) or np.any(alpha <= 0.0):
        raise ValueError(f"mdn_alpha must be finite and strictly positive, got {alpha.tolist()}")
    if not 0.0 < float(level) <= 1.0:
        raise ValueError(f"level must be in (0, 1], got {level}")
    if not isinstance(n_weight_samples, int) or isinstance(n_weight_samples, bool) or n_weight_samples < 10:
        raise ValueError(f"n_weight_samples must be an int >= 10, got {n_weight_samples!r}")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative int so the value can be replayed, got {seed!r}")

    weights = np.random.default_rng(seed).dirichlet(alpha, size=n_weight_samples)
    values = (rows[:, :1] + rows[:, 1:] @ weights.T).reshape(-1)
    threshold = np.quantile(values, level)
    return float(np.mean(values[values <= threshold]))
