"""The optional MDN mode: SubRep decides with a MetaMo-conditioned MDN's distribution.

The direct mapping (`MetaMoController`) stays the default. In this mode, per step:

1. MetaMo's signal is read as usual; its epsilon and CVaR tail level are kept.
2. psi (the observation plus MetaMo's named state, `bridge/mdn_context.py`) goes
   to the MDN, which predicts a Dirichlet concentration and a support region.
   A prediction that breaks the constraints raises.
3. If the Dirichlet mean lies outside its own region, the prediction is not
   used: the step runs as the direct mapping (MetaMo's weights, full-simplex
   PDS, no CVaR) through the fallback pipeline, and is recorded as refused.
   Otherwise the mean replaces MetaMo's weights for this step, so selection
   scores delta_r + mean . delta_n: the expected score under the distribution.
4. Certification is the base controller's: the task-failure guard first, in the
   bridge, so a task failure never reaches a gate; then the pipeline with psi
   as the MDN's input. What the pipeline checks is set by `mdn_pipeline`:
   PDS over the MDN's region or over the full simplex, and CVaR over the full
   distribution or not, admitted by either gate. The full-simplex settings
   check every weighting on every call, whatever weights the pipeline has
   already recorded for that start. A skill CVaR alone admits is recorded with
   the route CVAR and its CVaR evidence, so it converts into a certificate.
5. The flown outcome goes back to MetaMo, which appraises it with its own
   weights, as in the direct mapping.

The controller records the prediction per step (`StepRecord.mdn`); each
candidate's gate verdicts are in its record's metadata (`last_records`).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .controller import MetaMoController
from .mdn_context import build_mdn_context
from .mdn_priorities import ContextualMdnPriorities
from .protocol import GovernorSignal

# The arms of the comparison: what the pipeline checks in each.
MDN_MODES = {
    # PDS over the MDN's region, or CVaR over its distribution.
    "mdn": {"region": True, "cvar": True},
    # The same, with PDS over the full simplex: isolates the region's effect.
    "mdn_full_simplex": {"region": False, "cvar": True},
    # Selection by the MDN mean, PDS over the full simplex, no CVaR.
    "mdn_selection": {"region": False, "cvar": False},
    # Each mode not over the MDN's region checks the full simplex on every call.
}


def mdn_pipeline(
    mdn: ContextualMdnPriorities,
    *,
    mode: str,
    cvar_samples: int,
    num_objectives: Optional[int] = None,
    cvar_seed: Optional[int] = None,
) -> Any:
    """The runtime pipeline for one MDN mode, around the conditioned model.

    The model is called with psi (`mdn_context=`); the certificate key stays
    the observation. PDS is the base gate, over the MDN's region or over the
    full simplex on every call. Gate verdicts and the admission route are
    recorded, so a CVaR-only admission is told apart from a PDS one; with
    `cvar_seed`, its CVaR value can be computed again exactly.
    """
    from utils.mdn_runtime_pipeline import RuntimeCertificationPipeline, RuntimePipelineConfig
    from utils.weight_set_store import WeightSetStore

    if mode not in MDN_MODES:
        raise ValueError(f"mode must be one of {sorted(MDN_MODES)}, got {mode!r}")
    settings = MDN_MODES[mode]
    return RuntimeCertificationPipeline(
        model=mdn.model,
        weight_store=WeightSetStore(num_objectives=num_objectives or len(mdn.objectives)),
        config=RuntimePipelineConfig(
            gate_type="PDS",
            use_cvar=settings["cvar"],
            require_cds_or_cvar=True,
            cvar_samples=int(cvar_samples),
            train_support_after_certify=False,
            pds_over_mdn_support=settings["region"],
            pds_over_full_simplex=not settings["region"],
            record_gate_verdicts=True,
            cvar_seed=cvar_seed,
        ),
    )


def direct_pipeline(mdn: ContextualMdnPriorities, *, cvar_samples: int) -> Any:
    """The direct mapping's pipeline: PDS over the full simplex on every call, no CVaR.

    Used for refused steps. The model is never called: no gate here reads it.
    """
    from utils.mdn_runtime_pipeline import RuntimeCertificationPipeline, RuntimePipelineConfig
    from utils.weight_set_store import WeightSetStore

    return RuntimeCertificationPipeline(
        model=mdn.model,
        weight_store=WeightSetStore(num_objectives=len(mdn.objectives)),
        config=RuntimePipelineConfig(
            gate_type="PDS",
            use_cvar=False,
            cvar_samples=int(cvar_samples),
            train_support_after_certify=False,
            record_gate_verdicts=True,
            pds_over_full_simplex=True,
        ),
    )


CONTROLLER_MODES = ("mdn", "direct")


def build_metamo_controller(
    governor: Any,
    *,
    mode: str,
    mdn: Optional[ContextualMdnPriorities] = None,
    pipeline: Any = None,
    cvar_samples: int = 1000,
    seed: int = 42,
    epsilon_scale: Any = None,
) -> MetaMoController:
    """The MetaMo controller for one mode: the MDN mode (the default) or the direct mapping.

    * `mode="mdn"`: an `MdnConditionedController` around `mdn`, with the MDN
      mode's pipeline (PDS over the MDN's region or CVaR, CVaR samples seeded
      from `seed`) and the direct-mapping fallback pipeline. Needs `mdn`.
    * `mode="direct"`: the plain `MetaMoController` around `pipeline`, with
      MetaMo's weights used as they are. Needs `pipeline`.
    """
    if mode not in CONTROLLER_MODES:
        raise ValueError(f"mode must be one of {CONTROLLER_MODES}, got {mode!r}")
    if mode == "direct":
        if pipeline is None:
            raise ValueError("the direct mapping needs a pipeline")
        return MetaMoController(governor, pipeline, seed=seed, epsilon_scale=epsilon_scale)
    if mdn is None:
        raise ValueError(
            "the MDN mode needs a MetaMo-conditioned MDN (bridge/mdn_priorities.py); "
            "use mode='direct' for the direct mapping"
        )
    return MdnConditionedController(
        governor,
        mdn_pipeline(mdn, mode="mdn", cvar_samples=cvar_samples, cvar_seed=seed),
        mdn=mdn,
        fallback_pipeline=direct_pipeline(mdn, cvar_samples=cvar_samples),
        seed=seed,
        epsilon_scale=epsilon_scale,
    )


class MdnConditionedController(MetaMoController):
    """`MetaMoController` with the weights, and the MDN's input, from a MetaMo-conditioned MDN.

    Args:
        governor, pipeline: as for `MetaMoController`; `pipeline` is the MDN
            mode's (`mdn_pipeline`).
        mdn: the conditioned model.
        fallback_pipeline: the direct mapping's (`direct_pipeline`), used when
            the prediction is refused.
        seed, epsilon_scale: as for `MetaMoController`.
    """

    def __init__(
        self,
        governor: Any,
        pipeline: Any,
        *,
        mdn: ContextualMdnPriorities,
        fallback_pipeline: Any,
        seed: int = 42,
        epsilon_scale: Any = None,
    ) -> None:
        super().__init__(governor, pipeline, seed=seed, epsilon_scale=epsilon_scale)
        self.mdn = mdn
        self.fallback_pipeline = fallback_pipeline
        self._refused = False

    def _signal_for(
        self, context: np.ndarray
    ) -> Tuple[GovernorSignal, Optional[np.ndarray], Optional[Dict[str, Any]]]:
        signal = self.governor.signal()
        psi = build_mdn_context(context, self.governor, expected_names=self.mdn.feature_names)
        prediction = self.mdn.predict(psi)
        metamo_weights = np.asarray(signal.weights, dtype=np.float64)
        record: Dict[str, Any] = {
            **prediction.as_record(),
            "metamo_weights": [float(v) for v in metamo_weights],
            "metamo_inside_region": prediction.contains(metamo_weights),
            "refused": not prediction.inside_own_region,
            "psi": [float(v) for v in psi.values],
        }
        self._refused = record["refused"]
        if self._refused:
            return signal, None, record
        return (
            GovernorSignal(
                weights=prediction.mean,
                pds_epsilon=signal.pds_epsilon,
                cvar_tail_level=signal.cvar_tail_level,
            ),
            psi.values,
            record,
        )

    def certify(self, **kwargs: Any):
        """The base certification, through the fallback pipeline on a refused step."""
        if not self._refused:
            return super().certify(**kwargs)
        active = self.pipeline
        self.pipeline = self.fallback_pipeline
        try:
            return super().certify(**kwargs)
        finally:
            self.pipeline = active
