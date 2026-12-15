"""A Motive Decomposition Network conditioned on MetaMo, and its versioned checkpoint.

The network reads psi (`bridge/mdn_context.py`): the observation, MetaMo's
goals and modulators, and the last feedback. It gives a Dirichlet
concentration alpha over the objective weights and SASP support values s
(`generator/mdn.py`), whose region W_x = {w in the simplex : w_i <= s_i} is
the set of weights the prediction stands behind.

`ContextualMdnPriorities` is the one entry point:

* `model` is what the runtime pipeline calls (`mdn_context=` psi): it
  normalises psi with the statistics stored in the checkpoint, so the
  pipeline and the certificate audit fields see psi itself;
* `predict(psi)` checks the prediction (alpha positive and finite, s in
  [0, 1], sum(s) >= 1) and raises rather than returning one that breaks the
  constraints;
* `priority_source(...)` gives goal decomposition's `PrioritySource` shape,
  so the same model can serve it without changing it.

Checkpoints are version "2.0". `decomposition.mdn_priorities.MdnPriorities`
accepts only "1.0", so neither loader can take the other's file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn

from generator.mdn import MotiveDecompositionNetwork

from .mdn_context import MdnContext

CHECKPOINT_VERSION = "2.0"
_NUM_SKILLS = 1  # the MDN's auxiliary skill heads are not used here
_TOLERANCE = 1e-6
_SCALE_FLOOR = 1e-6


class NormalisedMdn(nn.Module):
    """An MDN behind the input normalisation it was trained with."""

    def __init__(self, network: MotiveDecompositionNetwork, mean: np.ndarray, scale: np.ndarray) -> None:
        super().__init__()
        mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        scale = np.asarray(scale, dtype=np.float32).reshape(-1)
        if mean.shape != (network.input_dim,) or scale.shape != (network.input_dim,):
            raise ValueError(
                f"normalisation must have {network.input_dim} entries, got {mean.size} and {scale.size}"
            )
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(scale)) and np.all(scale > 0.0)):
            raise ValueError("normalisation must be finite, with a positive scale")
        self.network = network
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("scale", torch.as_tensor(scale))
        self.input_dim = network.input_dim
        self.num_objectives = network.num_objectives
        self.device = "cpu"

    def forward_inference(self, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        context = torch.as_tensor(context, dtype=torch.float32)
        return self.network.forward_inference((context - self.mean) / self.scale)


@dataclass(frozen=True)
class MdnPrediction:
    """One checked prediction."""

    alpha: np.ndarray
    support: np.ndarray

    @property
    def concentration(self) -> float:
        return float(self.alpha.sum())

    @property
    def mean(self) -> np.ndarray:
        """The Dirichlet mean: the weights the MDN mode selects with."""
        return self.alpha / self.alpha.sum()

    @property
    def inside_own_region(self) -> bool:
        """Whether the mean lies in W_x; if not, the prediction contradicts itself."""
        return bool(np.all(self.mean <= self.support + _TOLERANCE))

    def contains(self, weights: Sequence[float]) -> bool:
        """Whether `weights` lie in this prediction's region."""
        return bool(np.all(np.asarray(weights, dtype=np.float64) <= self.support + _TOLERANCE))

    def as_record(self) -> Dict[str, Any]:
        return {
            "mean": [float(v) for v in self.mean],
            "concentration": [float(v) for v in self.alpha],
            "concentration_sum": self.concentration,
            "support": [float(v) for v in self.support],
            "inside_own_region": self.inside_own_region,
        }


def check_prediction(alpha: Any, support: Any) -> MdnPrediction:
    """The prediction, if it meets the constraints; ValueError otherwise."""
    alpha = np.asarray(alpha, dtype=np.float64).reshape(-1)
    support = np.asarray(support, dtype=np.float64).reshape(-1)
    if alpha.shape != support.shape or alpha.size == 0:
        raise ValueError(f"alpha {alpha.shape} and support {support.shape} must cover the same objectives")
    if not (np.all(np.isfinite(alpha)) and np.all(alpha > 0.0)):
        raise ValueError(f"the MDN's concentration must be positive and finite, got {alpha.tolist()}")
    if not np.all(np.isfinite(support)):
        raise ValueError(f"the MDN's support values must be finite, got {support.tolist()}")
    if np.any(support < -_TOLERANCE) or np.any(support > 1.0 + _TOLERANCE):
        raise ValueError(f"the MDN's support values must lie in [0, 1], got {support.tolist()}")
    if support.sum() < 1.0 - _TOLERANCE:
        raise ValueError(f"the MDN's support values must sum to at least 1, got {support.tolist()}")
    return MdnPrediction(alpha=alpha, support=np.clip(support, 0.0, 1.0))


class ContextualMdnPriorities:
    """A MetaMo-conditioned MDN with its feature names and normalisation."""

    def __init__(
        self,
        network: MotiveDecompositionNetwork,
        *,
        objectives: Sequence[str],
        feature_names: Sequence[str],
        mean: Sequence[float],
        scale: Sequence[float],
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.objectives = tuple(objectives)
        self.feature_names = tuple(feature_names)
        if network.num_objectives != len(self.objectives):
            raise ValueError(
                f"the MDN has {network.num_objectives} objectives, expected {len(self.objectives)}"
            )
        if network.input_dim != len(self.feature_names):
            raise ValueError(
                f"the MDN takes {network.input_dim} inputs but {len(self.feature_names)} features are named"
            )
        self.model = NormalisedMdn(network.eval(), np.asarray(mean), np.asarray(scale)).eval()
        self.metadata: Dict[str, Any] = dict(metadata or {})

    def predict(self, context: MdnContext) -> MdnPrediction:
        """The checked prediction for one input; refuses an input with other features."""
        context.check_names(self.feature_names)
        with torch.no_grad():
            alpha, support = self.model.forward_inference(torch.as_tensor(context.values, dtype=torch.float32))
        return check_prediction(alpha.numpy(), support.numpy())

    def priority_source(
        self,
        features: Callable[[], Tuple[Sequence[str], Sequence[float]]],
        *,
        pds_epsilon: float = 0.0,
        cvar_tail_level: Optional[float] = None,
    ) -> Callable[[np.ndarray], Any]:
        """Goal decomposition's `PrioritySource`: observation -> `Priorities`, or None.

        `features` gives the governor's (names, values) at call time. None is
        returned when the mean lies outside its own region, as
        `decomposition.mdn_priorities.MdnPriorities` does.
        """
        from decomposition.verifier import MdnRegion, Priorities

        from .mdn_context import observation_names

        def source(observation: np.ndarray) -> Optional[Any]:
            obs = np.asarray(observation, dtype=np.float64).reshape(-1)
            names, values = features()
            context = MdnContext(
                names=observation_names(obs.size) + tuple(names),
                values=np.concatenate([obs, np.asarray(values, dtype=np.float64)]),
            )
            prediction = self.predict(context)
            region = MdnRegion(
                context=tuple(float(v) for v in context.values),
                alpha=tuple(float(v) for v in prediction.alpha),
                support_directions=tuple(tuple(map(float, row)) for row in np.eye(len(self.objectives))),
                support_values=tuple(float(v) for v in prediction.support),
            )
            try:
                return Priorities(
                    weights=tuple(float(v) for v in prediction.mean),
                    pds_epsilon=pds_epsilon,
                    cvar_tail_level=cvar_tail_level,
                    region=region,
                )
            except ValueError:
                return None

        return source

    # --- the checkpoint ---------------------------------------------------------

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        network = self.model.network
        torch.save(
            {
                "checkpoint_version": CHECKPOINT_VERSION,
                "objectives": list(self.objectives),
                "feature_names": list(self.feature_names),
                "input_dim": network.input_dim,
                "hidden_dim": network.hidden_dim,
                "normalisation": {
                    "mean": [float(v) for v in self.model.mean.numpy()],
                    "scale": [float(v) for v in self.model.scale.numpy()],
                },
                "metadata": self.metadata,
                "state_dict": network.state_dict(),
            },
            path,
        )
        return path

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        objectives: Sequence[str],
        feature_names: Optional[Sequence[str]] = None,
    ) -> "ContextualMdnPriorities":
        """Load a version "2.0" checkpoint, refusing one that does not fit.

        Refused: a missing file, another version, other objectives, feature
        names other than `feature_names` (when given) or not matching the
        network's input size, and missing or malformed normalisation.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"no MDN checkpoint at {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"{path} is not an MDN checkpoint")
        version = checkpoint.get("checkpoint_version")
        if version != CHECKPOINT_VERSION:
            raise ValueError(
                f"MDN checkpoint version {version!r} is not supported; a MetaMo-conditioned "
                f"MDN needs version {CHECKPOINT_VERSION!r}"
            )
        if checkpoint.get("objectives") != list(objectives):
            raise ValueError(
                f"MDN checkpoint was trained for objectives {checkpoint.get('objectives')}, "
                f"not {list(objectives)}"
            )
        names = checkpoint.get("feature_names")
        if not isinstance(names, list) or not names:
            raise ValueError("MDN checkpoint names no input features")
        if feature_names is not None and list(feature_names) != names:
            raise ValueError(
                f"MDN checkpoint was trained on {len(names)} features {names}, "
                f"not the {len(list(feature_names))} given"
            )
        if checkpoint.get("input_dim") != len(names):
            raise ValueError(
                f"MDN checkpoint input size {checkpoint.get('input_dim')} does not match its "
                f"{len(names)} feature names"
            )
        normalisation = checkpoint.get("normalisation")
        if not isinstance(normalisation, Mapping) or not {"mean", "scale"} <= set(normalisation):
            raise ValueError("MDN checkpoint has no input normalisation")
        network = MotiveDecompositionNetwork(
            input_dim=len(names),
            num_objectives=len(objectives),
            hidden_dim=checkpoint["hidden_dim"],
            num_skills=_NUM_SKILLS,
        )
        network.load_state_dict(checkpoint["state_dict"])
        return cls(
            network,
            objectives=objectives,
            feature_names=names,
            mean=normalisation["mean"],
            scale=normalisation["scale"],
            metadata=checkpoint.get("metadata") or {},
        )


def fit_normalisation(inputs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-feature mean and standard deviation, with a floor so constant features stay finite."""
    inputs = np.asarray(inputs, dtype=np.float64)
    if inputs.ndim != 2 or inputs.shape[0] == 0:
        raise ValueError(f"inputs must be a non-empty (rows, features) array, got {inputs.shape}")
    return inputs.mean(axis=0), np.maximum(inputs.std(axis=0), _SCALE_FLOOR)
