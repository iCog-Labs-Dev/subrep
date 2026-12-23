"""The MetaMo loop on MO-LunarLander, asking OmegaClaw to explain each decision before it flies.

`ExplainingMixin` goes in front of either controller of bridge/mdn_controller.py:

* `ExplainingController`: the direct mapping (`MetaMoController`);
* `ExplainingMdnController`: the MDN mode (`MdnConditionedController`).

Either way the step does exactly what the controller's own step does, in the
same order:

    MetaMo signal [-> MDN prediction] -> certify -> select -> [explain] -> fly the selected skill -> MetaMo step

The explanation is requested between selection and the flight, by wrapping the
`outcome_for` callable the base step calls right after `select()`. So the base
loop runs unchanged, and an explanation can never describe a flight that has
already happened. The mixin also keeps what the step's signal recorded (the
MDN's prediction, in the MDN mode), without changing it.

The decision is SubRep's own. OmegaClaw's reply, including any advisory
concern, is recorded in `explanations` and in the adapter's audit log, and is
never applied: the pick, the flight and the feedback to MetaMo are the same
with or without it.
"""

from __future__ import annotations

import math
from time import perf_counter
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from bridge.controller import MetaMoController
from bridge.mdn_controller import MdnConditionedController

from integration.omegaclaw.contracts import CvarEvidence, RecommendationOutcome, RecommendationRequest
from .replay import advisory_codes
from .requests import (
    DIRECT_MODE,
    LUNAR_LANDER_OBJECTIVES,
    MDN_MODE,
    MdnCertification,
    build_request,
    candidates_from_records,
    task_context,
)

LIVE_MODES = (MDN_MODE, DIRECT_MODE)
# The demo's --gates values (demo/run_lunar_lander_metamo.py): PDS alone, PDS or
# CVaR, and CVaR alone.
DIRECT_GATES = ("pds", "pds-or-cvar", "cvar")


class ExplainingMixin:
    """Asks OmegaClaw to explain SubRep's decision before the selected skill flies.

    Args:
        explain: called with each `RecommendationRequest`, for example
            `OmegaRecommendationAdapter.recommend`. An exception from it is
            recorded and the flight goes ahead.
        objective_ids: the objective names, in delta_n order.
        flight_seed_offset: what the run adds to the decision seed for the
            flight: 0 in same-seed runs, the held-out offset otherwise. Used
            only to record the flight seed in the request's context.
        request_prefix: start of every request id.

    The remaining arguments are the controller's.
    """

    def __init__(
        self,
        *args: Any,
        explain: Callable[[RecommendationRequest], RecommendationOutcome],
        objective_ids: Sequence[str] = LUNAR_LANDER_OBJECTIVES,
        flight_seed_offset: int = 0,
        request_prefix: str = "lunar-live",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.explain = explain
        self.objective_ids = tuple(objective_ids)
        self.flight_seed_offset = int(flight_seed_offset)
        self.request_prefix = request_prefix
        self.explanations: list[dict[str, Any]] = []
        self._decision: Optional[tuple[list[Any], Any, Optional[str]]] = None
        self._context: Optional[np.ndarray] = None
        self._prediction: Optional[Mapping[str, Any]] = None

    @property
    def mode(self) -> str:
        return MDN_MODE if isinstance(self, MdnConditionedController) else DIRECT_MODE

    def _signal_for(self, context):
        signal, mdn_context, record = super()._signal_for(context)
        self._context = np.asarray(context)
        self._prediction = record
        return signal, mdn_context, record

    def select(self, records, signal):
        skill_id, score = super().select(records, signal)
        self._decision = (list(records), signal, skill_id)
        return skill_id, score

    def step(self, *, context, candidate_skills, baseline_stats, outcome_for, seed=None):
        # The start the candidates were certified on. Not `seed`: that is the
        # torch seed, the same on every step of a run.
        decision_seed = int(baseline_stats["seed"])
        self._decision = None
        self._prediction = None

        def explained_outcome_for(selected):
            self._explain_current(decision_seed)
            return outcome_for(selected)

        return super().step(
            context=context,
            candidate_skills=candidate_skills,
            baseline_stats=baseline_stats,
            outcome_for=explained_outcome_for,
            seed=seed,
        )

    def _direct_cvar(self) -> bool:
        """A direct-mapping step whose pipeline runs a CVaR gate."""
        return self.mode == DIRECT_MODE and bool(self.pipeline.config.use_cvar)

    def _certification(self) -> Optional[MdnCertification]:
        """What this step's gates checked, when an MDN took part in them.

        In the MDN mode, when the MDN's prediction was used. In the direct
        mapping, when the pipeline runs CVaR: over the full simplex, with the
        distribution of the MDN the pipeline runs CVaR with, for this start.
        """
        config = self.pipeline.config
        if self.mode == DIRECT_MODE:
            if not config.use_cvar:
                return None
            concentration, _ = self.pipeline._mdn_outputs(self._context)
            return MdnCertification(
                psi=np.asarray(self._context, dtype=np.float32).reshape(-1),
                concentration=concentration,
                support=(1.0,) * len(self.objective_ids),
                region=False,
                cvar=True,
                cvar_alone=not config.require_cds_or_cvar,
            )
        prediction = self._prediction
        if prediction is None or prediction["refused"]:
            return None
        return MdnCertification(
            psi=prediction["psi"],
            concentration=prediction["concentration"],
            support=prediction["support"],
            region=bool(config.pds_over_mdn_support),
            cvar=bool(config.use_cvar),
        )

    def _stored_route(self, record: Any) -> Optional[str]:
        """An admitted record's route, from the result the pipeline stored for it."""
        result = self.pipeline.get_certification_result(context=self._context, skill_id=record.skill_id)
        return None if result is None else result.admission_route

    def _cvar_evidence(self, record: Any) -> CvarEvidence:
        """A CVaR admission's evidence.

        In the MDN mode the pipeline derives each CVaR seed from its own seed,
        the start and the skill, so the value is computed again here, as the
        replay does, and must equal the record's. In the direct mapping the seed
        is drawn at random, so the value is read from the result the pipeline
        stored, which must be this step's.
        """
        if self.mode == DIRECT_MODE:
            return self._stored_cvar_evidence(record)
        return self._recomputed_cvar_evidence(record)

    def _recomputed_cvar_evidence(self, record: Any) -> CvarEvidence:
        from certification.cvar_test import CVaRGate

        pipeline = self.pipeline
        config = pipeline.config
        recorded = (record.metadata or {}).get("cvar_value")
        if config.cvar_seed is None or recorded is None:
            raise RuntimeError(
                f"the CVaR admission of {record.skill_id!r} cannot be computed again: "
                "the pipeline has no CVaR seed, or the record holds no CVaR value"
            )
        _, signal, _ = self._decision
        tail_level = float(pipeline._effective_cvar_confidence(signal.cvar_tail_level))
        seed = int(pipeline._cvar_seed_for(pipeline.weight_store.context_key(self._context), record.skill_id))
        concentration, _ = pipeline._mdn_outputs(np.asarray(self._prediction["psi"]))
        value = CVaRGate(confidence=tail_level, n_samples=config.cvar_samples).get_cvar(
            record.delta_r, np.asarray(record.delta_n), concentration, seed=seed
        )
        if not math.isclose(value, float(recorded), rel_tol=1e-9, abs_tol=1e-9):
            raise RuntimeError(
                f"the CVaR value of {record.skill_id!r} computed again, {value!r}, is not the "
                f"record's {recorded!r}"
            )
        return CvarEvidence(
            cvar_value=float(value),
            cvar_confidence=tail_level,
            cvar_samples=int(config.cvar_samples),
            cvar_seed=seed,
        )

    def _stored_cvar_evidence(self, record: Any) -> CvarEvidence:
        result = self.pipeline.get_certification_result(context=self._context, skill_id=record.skill_id)
        # A CVaR admission's margin is its CVaR value, so the stored result is this
        # step's only if its value is the record's margin.
        if (
            result is None
            or result.admission_route != "CVAR"
            or result.cvar_value is None
            or not math.isclose(float(result.cvar_value), float(record.admission_margin),
                                rel_tol=1e-9, abs_tol=1e-9)
        ):
            raise RuntimeError(
                f"the stored CVaR result of {record.skill_id!r} is not this step's: the start may have "
                "been certified before, and the direct mapping draws its CVaR seeds at random, so "
                "its value cannot be computed again"
            )
        return CvarEvidence(
            cvar_value=float(result.cvar_value),
            cvar_confidence=float(result.cvar_confidence),
            cvar_samples=int(result.cvar_samples),
            cvar_seed=int(result.cvar_seed),
        )

    def _explain_current(self, decision_seed: int) -> None:
        """Build this step's request from the decision `select()` just made, and ask."""
        if self._decision is None:
            raise RuntimeError("no decision to explain: select() was not called this step")
        records, signal, skill_id = self._decision
        scale = self.epsilon_scale
        tolerance = (
            scale.tolerance(signal.pds_epsilon) if scale is not None else float(signal.pds_epsilon)
        )
        modulators = (
            self.governor.modulator_summary()
            if hasattr(self.governor, "modulator_summary")
            else None
        )
        certification = self._certification()
        in_mdn_mode = self.mode == MDN_MODE
        refused = bool(self._prediction["refused"]) if in_mdn_mode else None
        flight_seed = decision_seed + self.flight_seed_offset
        step_index = self._step_index
        request_id = f"{self.request_prefix}-step{step_index}-seed{decision_seed}"
        # A request that cannot be built, or names another skill, is a bug in
        # this adapter: it raises rather than letting the run continue unexplained.
        request = build_request(
            objective_ids=self.objective_ids,
            weights=signal.weights,
            tolerance=tolerance,
            candidates=candidates_from_records(
                records,
                cvar_evidence=self._cvar_evidence,
                route_of=self._stored_route if self._direct_cvar() else None,
            ),
            selected_skill_id=skill_id,
            task_context=task_context(
                decision_step=step_index,
                decision_seed=decision_seed,
                flight_seed=flight_seed,
                pds_epsilon=signal.pds_epsilon,
                pds_tolerance=tolerance,
                modulators=modulators,
                mode=self.mode,
                prediction_refused=refused,
                cvar_tail_level=(
                    signal.cvar_tail_level if certification is not None and certification.cvar else None
                ),
            ),
            request_id=request_id,
            certification=certification,
        )
        entry: dict[str, Any] = {
            "step": step_index,
            "request_id": request_id,
            "decision_seed": decision_seed,
            "flight_seed": flight_seed,
            "subrep_selected": skill_id,
            "cvar_tail_level": float(signal.cvar_tail_level),
            "mode": self.mode,
            "prediction_refused": refused,
            "gate_types": {s.skill_id: s.gate_type for s in request.admitted_skills},
        }
        started = perf_counter()
        try:
            outcome = self.explain(request)
        except Exception as error:  # noqa: BLE001 - the decision must still fly
            entry.update(error=f"{type(error).__name__}: {error}", outcome=None,
                         advisory_concern_codes=[])
        else:
            entry.update(outcome=outcome.to_dict(), advisory_concern_codes=advisory_codes(outcome))
        entry["latency_seconds"] = perf_counter() - started
        self.explanations.append(entry)


class ExplainingController(ExplainingMixin, MetaMoController):
    """The direct mapping, asking OmegaClaw to explain each decision before it flies."""


class ExplainingMdnController(ExplainingMixin, MdnConditionedController):
    """The MDN mode, asking OmegaClaw to explain each decision before it flies."""


def settings_mode(settings: Mapping[str, Any]) -> str:
    """The mode a settings file runs: the comparison's run the MDN mode, the evaluation's the direct mapping."""
    return MDN_MODE if "checkpoint" in settings else DIRECT_MODE


def run_live(
    settings: Mapping[str, Any],
    *,
    first_seed: int,
    steps: int,
    flight_seed_offset: int,
    explain: Optional[Callable[[RecommendationRequest], RecommendationOutcome]],
    candidates: Optional[str] = None,
    make_episodes: Optional[Callable[[Any, Any], Any]] = None,
    mode: Optional[str] = None,
) -> dict[str, Any]:
    """Fly the MetaMo loop in one mode, explaining each decision.

    * The MDN mode takes the comparison's settings
      (experiments/lunar_lander_mdn/frozen_settings.json): its MDN checkpoint,
      checked by its SHA-256, candidates, appraisal scales and torch seed. The
      controller is built as `build_metamo_controller(mode="mdn")` builds it,
      and as the comparison builds its `mdn` arm.
    * The direct mapping takes an evaluation settings file and is built as
      experiments/lunar_lander_adaptive/run_evaluation.py builds its adaptive
      arm: the same demo options, appraisal scales, governor, pipeline, torch
      seed and epsilon scale. Its `gates` may be `pds`, `pds-or-cvar` or
      `cvar`; with CVaR, the pipeline runs it with the MDN at the settings'
      `mdn`, over the full simplex.

    Only the controller differs from the plain loop, and only by asking for an
    explanation before each flight. With `explain=None` the plain controller
    runs instead, which gives the same loop without OmegaClaw to compare
    against.

    Args:
        settings: a comparison or evaluation settings mapping.
        first_seed, steps: step k certifies on `first_seed + k`.
        flight_seed_offset: 0 flies each pick from the start it was certified
            on; a positive offset flies it from a start the gates never saw.
        candidates: a candidate set other than the settings' one (`ci` needs
            no PPO checkpoint).
        make_episodes: builds the episode source from `(env, candidates)`;
            defaults to the demo's `LiveEpisodes`.
        mode: "mdn" or "direct"; by default the settings' own mode
            (`settings_mode`). A mode the settings do not run is refused.

    Returns:
        `steps` (the loop's step records, as the demo writes them),
        `controller`, `argv`, `mode` and `printed` (the loop's rows).
    """
    expected = settings_mode(settings)
    mode = expected if mode is None else mode
    if mode not in LIVE_MODES:
        raise ValueError(f"mode must be one of {LIVE_MODES}, got {mode!r}")
    if mode != expected:
        raise ValueError(
            f"these settings run the {expected!r} mode, not {mode!r}: the MDN mode takes the "
            "comparison's settings, the direct mapping an evaluation's"
        )
    if mode == MDN_MODE:
        build = _mdn_loop
    else:
        if settings["gates"] not in DIRECT_GATES:
            raise ValueError(
                f"the direct mapping is explained with gates {DIRECT_GATES}; got {settings['gates']!r}"
            )
        build = _direct_loop
    return build(
        settings,
        first_seed=int(first_seed),
        steps=int(steps),
        flight_seed_offset=int(flight_seed_offset),
        explain=explain,
        candidates=candidates,
        make_episodes=make_episodes,
    )


def _fly(args: Any, settings: Mapping[str, Any], make_controller: Callable, make_episodes, kind: str) -> dict:
    import contextlib
    import io

    import demo.run_lunar_lander_metamo as lunar_demo

    torch_seed = int(settings["torch_seed"])
    env = lunar_demo.SubRepEnv(seed=args.seed)
    try:
        candidate_policies = lunar_demo.build_candidates(env, kind)
        episodes = (make_episodes or lunar_demo.LiveEpisodes)(env, candidate_policies)
        controller = make_controller()
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            step_records = lunar_demo.run_loop(args, episodes, controller, torch_seed=torch_seed)
    finally:
        env.close()
    return {"steps": step_records, "controller": controller, "printed": printed.getvalue()}


def _direct_loop(settings, *, first_seed, steps, flight_seed_offset, explain, candidates, make_episodes):
    import demo.run_lunar_lander_metamo as lunar_demo
    from env.lunar_lander_metamo import lunar_lander_epsilon_scale, make_lunar_lander_governor
    from experiments.lunar_lander_adaptive.run_evaluation import demo_argv

    argv = demo_argv(dict(settings), flight_seed_offset, fixed=False)
    argv += ["--steps", str(steps), "--seed", str(first_seed)]
    if candidates is not None:
        argv += ["--candidates", candidates]
    args = lunar_demo.parse_args(argv)
    torch_seed = int(settings["torch_seed"])
    scales = settings["appraisal_scales"]

    def make_controller() -> MetaMoController:
        governor = make_lunar_lander_governor(
            payoff_scale=float(scales["payoff"]),
            motive_scale=float(scales["motive"]),
            cvar_samples=args.cvar_samples,
        )
        pipeline = lunar_demo.build_pipeline(
            seed=torch_seed, gates=args.gates, cvar_samples=args.cvar_samples, mdn_path=args.mdn
        )
        scale = lunar_lander_epsilon_scale()
        if explain is None:
            return MetaMoController(governor, pipeline, seed=torch_seed, epsilon_scale=scale)
        return ExplainingController(
            governor,
            pipeline,
            seed=torch_seed,
            epsilon_scale=scale,
            explain=explain,
            flight_seed_offset=args.execute_seed_offset,
        )

    run = _fly(args, settings, make_controller, make_episodes, args.candidates)
    return {**run, "argv": argv, "mode": DIRECT_MODE}


def _mdn_loop(settings, *, first_seed, steps, flight_seed_offset, explain, candidates, make_episodes):
    import torch

    import demo.run_lunar_lander_metamo as lunar_demo
    from bridge.mdn_controller import build_metamo_controller, direct_pipeline, mdn_pipeline
    from env.lunar_lander_metamo import lunar_lander_epsilon_scale
    from experiments.lunar_lander_mdn import loop as comparison
    from experiments.lunar_lander_mdn.run_comparison import load_checkpoint

    model, _ = load_checkpoint(settings)
    scales = settings["appraisal_scales"]
    samples = int(settings["cvar_samples"])
    torch_seed = int(settings["torch_seed"])
    kind = candidates or settings["candidates"]
    argv = [
        "--mode", "mdn",
        "--candidates", kind,
        "--appraisal-scales", f"{float(scales['payoff'])!r},{float(scales['motive'])!r}",
        "--cvar-samples", str(samples),
        "--execute-seed-offset", str(flight_seed_offset),
        "--steps", str(steps),
        "--seed", str(first_seed),
        "--mdn-checkpoint", str(comparison.REPO / settings["checkpoint"]),
    ]
    args = lunar_demo.parse_args(argv)

    def make_controller() -> MetaMoController:
        governor = comparison.make_governor(settings)
        # As the comparison seeds its arms before building them.
        torch.manual_seed(torch_seed)
        scale = lunar_lander_epsilon_scale()
        if explain is None:
            return build_metamo_controller(
                governor, mode="mdn", mdn=model, cvar_samples=samples, seed=torch_seed,
                epsilon_scale=scale,
            )
        # The same parts build_metamo_controller(mode="mdn") puts together.
        return ExplainingMdnController(
            governor,
            mdn_pipeline(model, mode="mdn", cvar_samples=samples, cvar_seed=torch_seed),
            mdn=model,
            fallback_pipeline=direct_pipeline(model, cvar_samples=samples),
            seed=torch_seed,
            epsilon_scale=scale,
            explain=explain,
            flight_seed_offset=flight_seed_offset,
        )

    run = _fly(args, settings, make_controller, make_episodes, kind)
    return {**run, "argv": argv, "mode": MDN_MODE}
