"""Training targets for the MetaMo-conditioned MDN: MetaMo guides, measured outcomes adjust.

For one decision with admitted set A (the step's own epsilon, guard included):

    pick(w)  = argmax over A of delta_r + w . delta_n        (ties to the lowest id)
    gain(w)  = that skill's MEASURED delta_r + w . delta_n on the unseen start s + offset
    W*       = {w on the simplex : gain(w) >= 0}             (on a fixed lattice)

W* holds the weights whose own choice held up on a start the gates never saw.

    mean target     w_target = normalise((1 - lam) * w_meta + lam * centroid(W*))
                                (w_meta when W* is empty)
    concentration   alpha*   = kappa * w_target
    support target  s*_i     = max(max{w_i : w in W*}, w_meta_i)     (no target when W* is empty)

MetaMo's own weight anchors the mean and always lies in the support target;
the measured outcomes move the mean and set the region. A decision with
nothing admitted, or only the noop, carries no outcome target: no choice
depended on w there.

Every function is pure and takes the number of objectives from its inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

NOOP = "noop"
# The lattice step per number of objectives: fine for two, coarser above
# (step 0.02 at m = 3 is 1,326 points).
LATTICE_STEPS = {2: 0.001, 3: 0.02}
DEFAULT_LATTICE_STEP = 0.05


@dataclass(frozen=True)
class Option:
    """An admitted skill: its certified deltas and its measured deltas on the unseen start."""

    skill_id: str
    delta_r: float
    delta_n: Tuple[float, ...]
    held_out_delta_r: float
    held_out_delta_n: Tuple[float, ...]


def simplex_lattice(m: int, step: Optional[float] = None) -> np.ndarray:
    """Every point of the m-simplex whose coordinates are multiples of `step`."""
    step = LATTICE_STEPS.get(m, DEFAULT_LATTICE_STEP) if step is None else float(step)
    return _lattice(int(m), int(round(1.0 / step))).copy()


@lru_cache(maxsize=8)
def _lattice(m: int, parts: int) -> np.ndarray:
    if m < 1 or parts < 1:
        raise ValueError("the lattice needs m >= 1 objectives and at least one part")
    points = []

    def fill(prefix: list, left: int, remaining: int) -> None:
        if remaining == 1:
            points.append(prefix + [left])
            return
        for k in range(left + 1):
            fill(prefix + [k], left - k, remaining - 1)

    fill([], parts, m)
    lattice = np.asarray(points, dtype=np.float64) / parts
    lattice.setflags(write=False)
    return lattice


def picks(options: Sequence[Option], lattice: np.ndarray) -> np.ndarray:
    """For each lattice weight, the index (into `options`) of the skill SubRep would pick."""
    order = sorted(range(len(options)), key=lambda i: options[i].skill_id)
    delta_r = np.array([options[i].delta_r for i in order])
    delta_n = np.array([options[i].delta_n for i in order], dtype=np.float64)
    scores = delta_r[None, :] + lattice @ delta_n.T
    # argmax returns the first maximum: in id order, so ties go to the lowest id.
    return np.asarray(order)[np.argmax(scores, axis=1)]


def outcome_weight_set(options: Sequence[Option], lattice: np.ndarray) -> np.ndarray:
    """W*: the lattice weights whose pick holds up on the unseen start (gain >= 0)."""
    chosen = picks(options, lattice)
    held_r = np.array([o.held_out_delta_r for o in options])[chosen]
    held_n = np.array([o.held_out_delta_n for o in options], dtype=np.float64)[chosen]
    gain = held_r + np.einsum("ij,ij->i", lattice, held_n)
    return lattice[gain >= 0.0]


def has_outcome_target(options: Sequence[Option]) -> bool:
    """False when nothing, or only the noop, was admitted."""
    return any(o.skill_id != NOOP for o in options)


def mean_target(w_meta: Sequence[float], weight_set: np.ndarray, lam: float) -> np.ndarray:
    w_meta = _simplex_point(w_meta)
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lambda must be in [0, 1], got {lam}")
    if weight_set.size == 0:
        return w_meta
    target = (1.0 - lam) * w_meta + lam * weight_set.mean(axis=0)
    return target / target.sum()


def support_target(w_meta: Sequence[float], weight_set: np.ndarray) -> Optional[np.ndarray]:
    """The smallest box holding W* and MetaMo's weight; None when W* is empty."""
    if weight_set.size == 0:
        return None
    return np.maximum(weight_set.max(axis=0), _simplex_point(w_meta))


def decision_targets(
    w_meta: Sequence[float],
    options: Sequence[Option],
    *,
    lam: float,
    kappa: float,
    lattice: Optional[np.ndarray] = None,
) -> dict:
    """The targets of one decision.

    Returns `alpha` (always), `support` (None when there is no outcome target
    or W* is empty), `w_target`, and `weight_set_size` (None without an
    outcome target).
    """
    w_meta = _simplex_point(w_meta)
    if kappa <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    for option in options:
        if len(option.delta_n) != w_meta.size or len(option.held_out_delta_n) != w_meta.size:
            raise ValueError(f"{option.skill_id!r} has deltas for another number of objectives")
    if not has_outcome_target(options):
        return {"alpha": kappa * w_meta, "support": None, "w_target": w_meta, "weight_set_size": None}
    lattice = simplex_lattice(w_meta.size) if lattice is None else lattice
    weight_set = outcome_weight_set(options, lattice)
    target = mean_target(w_meta, weight_set, lam)
    return {
        "alpha": kappa * target,
        "support": support_target(w_meta, weight_set),
        "w_target": target,
        "weight_set_size": int(len(weight_set)),
    }


def options_from_row(row: Mapping[str, Any]) -> list:
    """The admitted options of a collected row (`collect.py`)."""
    return [
        Option(
            skill_id=c["skill_id"],
            delta_r=float(c["delta_r"]),
            delta_n=tuple(float(v) for v in c["delta_n"]),
            held_out_delta_r=float(c["held_out_delta_r"]),
            held_out_delta_n=tuple(float(v) for v in c["held_out_delta_n"]),
        )
        for c in row["candidates"]
        if c["admitted"]
    ]


def _simplex_point(w: Sequence[float]) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    if w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0.0) or abs(w.sum() - 1.0) > 1e-6:
        raise ValueError(f"weights must lie on the simplex, got {w.tolist()}")
    return w
