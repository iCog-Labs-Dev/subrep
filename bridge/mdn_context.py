"""The MDN's input when it is conditioned on MetaMo: the observation plus MetaMo's state.

    psi = [ environment observation | MetaMo goals G | modulators M | last feedback ]

The observation comes from the environment; the rest comes from the governor's
`context_features()`, which names its own numbers. This module only puts them
together and checks them, so it needs no MetaMo import and fixes no size: a
governor with other goals, or an environment with another observation,
gives another, equally checked, input.

Everything in psi must be known before the decision it conditions. The
controller reads it before certification, and the governor's features change
only when `governor.step()` appraises a flown outcome, after the decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

OBSERVATION_PREFIX = "observation_"


@dataclass(frozen=True)
class MdnContext:
    """One input for a MetaMo-conditioned MDN: named, ordered, finite."""

    names: tuple[str, ...]
    values: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float64).reshape(-1)
        names = tuple(str(name) for name in self.names)
        if len(names) != values.size:
            raise ValueError(f"{len(names)} feature names for {values.size} values")
        if len(set(names)) != len(names):
            raise ValueError("feature names must be unique")
        if not np.all(np.isfinite(values)):
            bad = [name for name, value in zip(names, values) if not np.isfinite(value)]
            raise ValueError(f"MDN input features must be finite; not finite: {bad}")
        values = values.copy()
        values.setflags(write=False)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "values", values)

    def check_names(self, expected: Sequence[str]) -> None:
        """Refuse an input whose features are not exactly `expected`, in that order."""
        expected = tuple(expected)
        if self.names != expected:
            missing = [name for name in expected if name not in self.names]
            extra = [name for name in self.names if name not in expected]
            raise ValueError(
                f"MDN input features differ from the model's: {len(self.names)} given, "
                f"{len(expected)} expected; missing {missing}, unexpected {extra}"
                + ("; same names, different order" if not missing and not extra else "")
            )


def observation_names(size: int) -> tuple[str, ...]:
    return tuple(f"{OBSERVATION_PREFIX}{i}" for i in range(int(size)))


def build_mdn_context(
    observation: Any,
    governor: Any,
    *,
    expected_names: Optional[Sequence[str]] = None,
) -> MdnContext:
    """psi for one decision: the observation, then the governor's named features.

    Raises:
        ValueError: the observation is empty, a value is not finite, or the
            names differ from `expected_names` when given.
        TypeError: the governor has no `context_features()`.
    """
    obs = np.asarray(observation, dtype=np.float64).reshape(-1)
    if obs.size == 0:
        raise ValueError("the observation must not be empty")
    features = getattr(governor, "context_features", None)
    if features is None:
        raise TypeError(
            f"{type(governor).__name__} has no context_features(); a MetaMo-conditioned "
            "MDN needs a governor that names its state"
        )
    names, values = features()
    context = MdnContext(
        names=observation_names(obs.size) + tuple(names),
        values=np.concatenate([obs, np.asarray(values, dtype=np.float64).reshape(-1)]),
    )
    if expected_names is not None:
        context.check_names(expected_names)
    return context
