"""The MetaMo loop on MO-LunarLander, asking OmegaClaw to explain each decision before it flies.

`ExplainingController` is a `MetaMoController` (bridge/controller.py) whose step
does exactly what the base step does, in the same order:

    MetaMo signal -> certify -> select -> [explain] -> fly the selected skill -> MetaMo step

The explanation is requested between selection and the flight, by wrapping the
`outcome_for` callable the base step calls right after `select()`. So the base
loop runs unchanged, and an explanation can never describe a flight that has
already happened.

The decision is SubRep's own. OmegaClaw's reply, including any advisory
concern, is recorded in `explanations` and in the adapter's audit log, and is
never applied: the pick, the flight and the feedback to MetaMo are the same
with or without it.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable, Mapping, Optional, Sequence

from bridge.controller import MetaMoController

from ..contracts import RecommendationOutcome, RecommendationRequest
from .replay import advisory_codes
from .requests import (
    LUNAR_LANDER_OBJECTIVES,
    build_request,
    candidates_from_records,
    task_context,
)


class ExplainingController(MetaMoController):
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

    The remaining arguments are `MetaMoController`'s.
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

    def select(self, records, signal):
        skill_id, score = super().select(records, signal)
        self._decision = (list(records), signal, skill_id)
        return skill_id, score

    def step(self, *, context, candidate_skills, baseline_stats, outcome_for, seed=None):
        # The start the candidates were certified on. Not `seed`: that is the
        # torch seed, the same on every step of a run.
        decision_seed = int(baseline_stats["seed"])
        self._decision = None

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
        flight_seed = decision_seed + self.flight_seed_offset
        step_index = self._step_index
        request_id = f"{self.request_prefix}-step{step_index}-seed{decision_seed}"
        # A request that cannot be built, or names another skill, is a bug in
        # this adapter: it raises rather than letting the run continue unexplained.
        request = build_request(
            objective_ids=self.objective_ids,
            weights=signal.weights,
            tolerance=tolerance,
            candidates=candidates_from_records(records),
            selected_skill_id=skill_id,
            task_context=task_context(
                decision_step=step_index,
                decision_seed=decision_seed,
                flight_seed=flight_seed,
                pds_epsilon=signal.pds_epsilon,
                pds_tolerance=tolerance,
                modulators=modulators,
            ),
            request_id=request_id,
        )
        entry: dict[str, Any] = {
            "step": step_index,
            "request_id": request_id,
            "decision_seed": decision_seed,
            "flight_seed": flight_seed,
            "subrep_selected": skill_id,
            "cvar_tail_level": float(signal.cvar_tail_level),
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


def run_live(
    settings: Mapping[str, Any],
    *,
    first_seed: int,
    steps: int,
    flight_seed_offset: int,
    explain: Optional[Callable[[RecommendationRequest], RecommendationOutcome]],
    candidates: Optional[str] = None,
    make_episodes: Optional[Callable[[Any, Any], Any]] = None,
) -> dict[str, Any]:
    """Fly the MetaMo loop as the evaluation's adaptive arm does, explaining each decision.

    The loop is built from an evaluation settings file exactly as
    experiments/lunar_lander_adaptive/run_evaluation.py builds its adaptive arm:
    the same demo options, appraisal scales, governor, pipeline, torch seed and
    epsilon scale. Only the controller differs, and only by asking for an
    explanation before each flight. With `explain=None` the plain
    `MetaMoController` runs instead, which gives the same loop without OmegaClaw
    to compare against.

    Args:
        settings: an evaluation settings mapping (`load_settings`).
        first_seed, steps: step k certifies on `first_seed + k`.
        flight_seed_offset: 0 flies each pick from the start it was certified
            on; a positive offset flies it from a start the gates never saw.
        candidates: a candidate set other than the settings' one (`ci` needs
            no PPO checkpoint).
        make_episodes: builds the episode source from `(env, candidates)`;
            defaults to the demo's `LiveEpisodes`.

    Returns:
        `steps` (the loop's step records, as the evaluation writes them),
        `controller`, `argv` and `printed` (the loop's rows).
    """
    import contextlib
    import io

    import demo.run_lunar_lander_metamo as lunar_demo
    from env.lunar_lander_metamo import (
        lunar_lander_epsilon_scale,
        make_lunar_lander_governor,
    )
    from experiments.lunar_lander_adaptive.run_evaluation import demo_argv

    if settings["gates"] != "pds":
        # The request labels every admission CDS or PDS and every rejection a
        # guard or PDS failure; a skill admitted by CVaR alone fits neither.
        raise ValueError(
            f"only settings whose PDS gate alone admits can be explained; got gates {settings['gates']!r}"
        )
    argv = demo_argv(dict(settings), int(flight_seed_offset), fixed=False)
    argv += ["--steps", str(int(steps)), "--seed", str(int(first_seed))]
    if candidates is not None:
        argv += ["--candidates", candidates]
    args = lunar_demo.parse_args(argv)

    torch_seed = int(settings["torch_seed"])
    scales = settings["appraisal_scales"]
    env = lunar_demo.SubRepEnv(seed=args.seed)
    try:
        candidate_policies = lunar_demo.build_candidates(env, args.candidates)
        episodes = (make_episodes or lunar_demo.LiveEpisodes)(env, candidate_policies)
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
            controller: MetaMoController = MetaMoController(
                governor, pipeline, seed=torch_seed, epsilon_scale=scale
            )
        else:
            controller = ExplainingController(
                governor,
                pipeline,
                seed=torch_seed,
                epsilon_scale=scale,
                explain=explain,
                flight_seed_offset=args.execute_seed_offset,
            )
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            step_records = lunar_demo.run_loop(args, episodes, controller, torch_seed=torch_seed)
    finally:
        env.close()
    return {
        "steps": step_records,
        "controller": controller,
        "argv": argv,
        "printed": printed.getvalue(),
    }
