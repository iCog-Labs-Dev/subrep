"""
One village night as a chain of certified decisions.

At each decision point the agent observes the world state x and:

1. takes the motive weights for x from a weight source: the scenario schedule
   (certified over the full simplex), or a trained MDN that also gives a
   region of plausible weights W_x to certify over (with a weight store, the
   region of x's partition only ever grows, as the paper requires);
2. evaluates every option that can start at x with paired rollouts in a
   separate simulator started from a copy of x, so the world itself is never
   used for testing;
3. admits options with the confidence-bounded CDS / PDS gate, Holm-corrected
   across the options assessed at x, or, when both
   fail and the MDN gives a weight distribution D_x, with the paper's PDS-CVaR
   gate, and places their certificates in a skill library that holds only the
   options admitted at x;
4. by default admitted options are ranked by the mean improvement score
   delta_r + w . delta_n; under the robust rule they are ranked by the
   worst-case raw value over W_x. Waiting happens when no admitted option beats
   the baseline under the active rule (with
   ``gated=False`` every assessed option competes, certified or not, which
   shows what the gates prevent);
5. runs the chosen option in the world until it terminates.

The world is the simulator by default, or the real server: the simulator
always predicts (step 2) and the world only executes (step 5). A world that
restores saved snapshots instead of accepting a state is reset with
``reset_options``, such as ``{"snapshot_id": "dusk_v2"}``.

Options are judged over the rest of the night (option, then the baseline until
sunrise). The night always runs to sunrise, after delivery too, unless the
player dies or the contract fails first.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Callable, Iterable

import numpy as np

from certification.certificate_schema import Certificate
from certification.cvar_test import outcome_cvar
from certification.statistical_gate import holm_gates
from env.skill_executor import SkillExecutor
from library.skill_library import SkillLibrary
from schemas.minecraft_objective_schema import VILLAGE_SYNTHETIC_OBJECTIVE_SCHEMA
from utils.mdn_contracts import CandidateSkillRecord
from utils.mdn_selection import robust_raw_score, select_best_candidate
from utils.support_geometry import make_basis_query_directions
from utils.weight_set_store import WeightSetStore
from village_sim.contexts import PARTITIONS, partition_of
from village_sim.env import VillageEnv
from village_sim.motives import MOTIVE_NAMES, phi
from village_sim.options import CANDIDATE_OPTIONS, PROTECTED_WAIT, VillageOption
from village_sim.rollouts import evaluate_option, return_scale, steps_to_sunrise
from village_sim.state import VillageState
from village_sim.weights import ScenarioWeights, WeightView, region_vertices

WeightModel = Callable[[VillageState], WeightView]
CVAR_LEVEL = 0.1
# Dirichlet weight samples per paired outcome for PDS-CVaR, as in CVaRGate.
CVAR_WEIGHT_SAMPLES = 1000
# PDS-CVaR admits only on at least as many pairs as the offline pipeline's
# minimum, so a tail estimate never rests on a handful of rollouts.
MIN_CVAR_ROLLOUTS = 30
# The weight store keeps float32 points, so a stored region counts as grown
# only when a support value rises by more than float32 rounding.
REGION_GROWTH_TOLERANCE = 1e-6


def partition_context(state: VillageState) -> np.ndarray:
    """One-hot key of the partition ``state`` is in, for the weight store."""
    return np.eye(len(PARTITIONS))[PARTITIONS.index(partition_of(state))]


@dataclass(frozen=True)
class Assessment:
    """How one option fared at a decision point.

    ``score`` is the mean improvement score ``mean_delta_r + w . mean_delta_n``.
    The new raw fields are raw-form outcomes, and ``robust_score`` /
    ``baseline_robust_score`` are robust raw scores under W_x, not values
    comparable to zero.
    """

    option_id: str
    gate: str | None
    mean_delta_r: float
    mean_delta_n: tuple[float, ...]
    lower_bound: float
    mean_option_steps: float
    score: float
    mean_raw_r: float
    mean_raw_n: tuple[float, ...]
    mean_baseline_r: float
    mean_baseline_n: tuple[float, ...]
    robust_score: float
    baseline_robust_score: float
    cvar: float | None = None


@dataclass(frozen=True)
class Decision:
    """One decision and what happened when its option ran in the world.

    ``score`` is the chosen option's score under ``selection_rule``.
    """

    index: int
    world_tick: int
    partition: str
    weight_source: str
    weights: tuple[float, ...]
    support_values: tuple[float, ...] | None
    assessments: tuple[Assessment, ...]
    chosen: str
    score: float | None
    steps: int
    payoff: float
    events: tuple[str, ...]
    phi_before: tuple[float, ...]
    phi_after: tuple[float, ...]
    selection_rule: str = "mean"


@dataclass(frozen=True)
class Choice:
    """A decision as it is made, before its option runs, for a live display.

    A ``Decision`` is only complete once its option has finished; a viewer
    watching the world needs the choice while the bot is still carrying it out.
    ``score`` is the chosen option's score under ``selection_rule``.
    """

    index: int
    world_tick: int
    partition: str
    weights: tuple[float, ...]
    assessments: tuple[Assessment, ...]
    chosen: str
    score: float | None
    # The region W_x the options were certified over; None means the full simplex.
    support_values: tuple[float, ...] | None = None
    selection_rule: str = "mean"


@dataclass
class NightResult:
    """The full trace of one night."""

    seed: int
    decisions: list[Decision]
    final_state: VillageState
    certificates: list[Certificate] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)

    @property
    def task_status(self) -> str:
        return self.final_state.task_status

    @property
    def casualties(self) -> int:
        return len(self.final_state.villager_health) - self.final_state.villagers_alive

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "task_status": self.task_status,
            "casualties": self.casualties,
            "final_world_tick": self.final_state.world_tick,
            "final_reputation": self.final_state.reputation,
            "final_phi": [float(v) for v in phi(self.final_state)],
            "decisions": [asdict(d) for d in self.decisions],
            "certificate_ids": [c.skill_id for c in self.certificates],
            "evidence_pairs": len(self.evidence),
        }


def add_certified(library: SkillLibrary, cert: Certificate, policy: Callable) -> bool:
    """Add ``cert`` to ``library`` with the weight region it was certified over."""
    return library.add_skill(
        cert.skill_id,
        cert,
        policy,
        weight_region_type=cert.weight_region_type,
        certification_context=cert.certification_context,
        mdn_alpha=cert.mdn_alpha,
        wx_support_directions=cert.wx_support_directions,
        wx_support_values=cert.wx_support_values,
    )


def _should_wait(selection_rule: str, score: float | None, baseline_robust_score: float | None = None) -> bool:
    """Apply the active rule's wait threshold to a chosen option."""
    if score is None:
        return True
    if selection_rule == "mean":
        return score <= 0.0
    if selection_rule == "robust_raw":
        if baseline_robust_score is None:
            raise ValueError("baseline_robust_score is required for robust_raw selection")
        return score <= baseline_robust_score
    raise ValueError(f"selection_rule must be 'mean' or 'robust_raw', got {selection_rule!r}")


def _best_assessed(
    assessments: list[Assessment],
    selection_rule: str,
) -> tuple[str | None, float | None]:
    """Highest-scoring option among all assessed ones, certified or not."""
    if not assessments:
        return None, None
    if selection_rule == "mean":
        best = sorted(assessments, key=lambda a: (-a.score, a.option_id))[0]
        return best.option_id, best.score
    if selection_rule == "robust_raw":
        best = sorted(assessments, key=lambda a: (-a.robust_score, a.option_id))[0]
        return best.option_id, best.robust_score
    raise ValueError(
        f"selection_rule must be 'mean' or 'robust_raw', got {selection_rule!r}"
    )


class _EventLog:
    """Pass-through env wrapper that keeps the events and payoffs of each step."""

    def __init__(self, env: VillageEnv) -> None:
        self.env = env
        self.events: list[str] = []
        self.payoff = 0.0

    @property
    def metadata(self) -> dict:
        return self.env.metadata

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        out = self.env.step(action)
        self.events.extend(out[4].get("events", ()))
        self.payoff += float(out[4]["task_payoff"])
        return out

    def close(self) -> None:
        self.env.close()


class NightRunner:
    """Runs village nights with gated, weight-driven option selection."""

    def __init__(
        self,
        weight_model: WeightModel | None = None,
        options: Iterable[VillageOption] = CANDIDATE_OPTIONS,
        model_seeds: int = 30,
        gamma: float = 0.99,
        epsilon: float = 0.10,
        confidence: float = 0.95,
        max_decisions: int = 500,
        gated: bool = True,
        wait_steps: int = 5,
        weight_store: WeightSetStore | None = None,
        selection_rule: str = "mean",
    ) -> None:
        if model_seeds < 2:
            raise ValueError("model_seeds must be at least 2 for a confidence bound")
        if weight_store is not None and weight_store.num_objectives != len(MOTIVE_NAMES):
            raise ValueError(
                f"weight_store has {weight_store.num_objectives} objectives; the village needs {len(MOTIVE_NAMES)}"
            )
        if selection_rule not in ("mean", "robust_raw"):
            raise ValueError(
                f"selection_rule must be 'mean' or 'robust_raw', got {selection_rule!r}"
            )
        self.weight_store = weight_store
        self.weight_model = weight_model or ScenarioWeights()
        self.options = tuple(options)
        self.model_seeds = tuple(range(model_seeds))
        self.gamma = gamma
        self.epsilon = epsilon
        self.confidence = confidence
        self.max_decisions = max_decisions
        self.gated = gated
        self.wait_steps = wait_steps
        self.selection_rule = selection_rule
        self.model = VillageEnv()

    def grow_region(self, state: VillageState, view: WeightView) -> WeightView:
        """Merge the MDN's region into the stored one for x's partition.

        The paper keeps W_x(t+1) = conv(W_x(t) U W_new) so that a later region
        never invalidates earlier admissions (section 3.3). The capped simplex
        with caps max(s_old, s_new) contains that hull, so certifying over it is
        at least as strict, and the stored region never shrinks. Without a
        store, or for a weight source without a region, ``view`` is unchanged.
        """
        if self.weight_store is None or view.support_values is None:
            return view
        key = partition_context(state)
        merged = np.asarray(view.support_values, dtype=np.float64)
        grown = True
        if self.weight_store.get_weight_set(key) is not None:
            stored = self.weight_store.get_support_values(key).astype(np.float64)
            grown = bool(np.any(merged > stored + REGION_GROWTH_TOLERANCE))
            merged = np.maximum(merged, stored)
        if grown:
            for vertex in region_vertices(merged):
                self.weight_store.observe_certified_weight(key, vertex)
        return replace(view, support_values=merged)

    def assess(
        self,
        state: VillageState,
        view: WeightView,
        label: str,
        created: str,
        cvar_seed: int = 0,
    ) -> tuple[list[Assessment], list[Certificate], list[dict]]:
        """Gate every startable option at ``state``; certify the admitted ones.

        Options are certified over ``view.support_values`` when the weight source
        gives a region, otherwise over the full simplex. CDS and PDS are decided
        for all startable options together with Holm's correction
        (``holm_gates``), so ``confidence`` is the chance that no option at this
        decision is wrongly admitted, not just each one on its own. With Dirichlet
        parameters available, every option also gets the paper's PDS-CVaR
        (Definition 3): the seeded CVaR at ``CVAR_LEVEL`` of delta_r + w . delta_n
        over its paired outcomes and w ~ Dirichlet(alpha). An option that fails
        CDS and PDS is admitted as CVAR when that value is non-negative and
        it rests on at least ``MIN_CVAR_ROLLOUTS`` pairs.

        Returns the assessments, the certificates of the admitted options, and
        every paired rollout behind them, tagged with the certificate skill id.
        """
        schema = VILLAGE_SYNTHETIC_OBJECTIVE_SCHEMA
        horizon = steps_to_sunrise(state, self.model.mission)
        region = view.support_values
        basis = make_basis_query_directions(len(view.weights))
        assessments: list[Assessment] = []
        certificates: list[Certificate] = []
        evidence: list[dict] = []
        sampled = []
        for option in self.options:
            if not option.can_start(state, self.model.mission):
                continue
            skill_id = f"{option.option_id}@{label}"
            pairs = evaluate_option(self.model, option, state, self.model_seeds, self.gamma)
            evidence.extend({"skill_id": skill_id, "context_id": label, **pair.to_dict()} for pair in pairs)
            sampled.append((option, skill_id, pairs))
        family = holm_gates(
            {skill_id: ([p.delta_r for p in pairs], [p.delta_n for p in pairs]) for _, skill_id, pairs in sampled},
            self.epsilon,
            self.confidence,
            region,
        )
        for option, skill_id, pairs in sampled:
            stats = family[skill_id].statistics
            gate = family[skill_id].gate
            bound = stats.lower_bound_over(region)
            score = float(stats.mean_delta_r + np.dot(view.weights, stats.mean_delta_n))
            mean_raw_r = float(np.mean([p.candidate.payoff for p in pairs]))
            mean_raw_n = tuple(
                float(v) for v in np.mean([p.candidate.motives for p in pairs], axis=0)
            )
            mean_baseline_r = float(np.mean([p.baseline.payoff for p in pairs]))
            mean_baseline_n = tuple(
                float(v) for v in np.mean([p.baseline.motives for p in pairs], axis=0)
            )
            robust_score = robust_raw_score(mean_raw_r, mean_raw_n, region)
            baseline_robust_score = robust_raw_score(
                mean_baseline_r,
                mean_baseline_n,
                region,
            )
            cvar = None
            outcomes = None
            if view.alpha is not None:
                outcomes = np.array([[p.delta_r, *p.delta_n] for p in pairs], dtype=np.float64)
                cvar = outcome_cvar(outcomes, view.alpha, CVAR_LEVEL, CVAR_WEIGHT_SAMPLES, cvar_seed)
                if gate is None and region is not None and stats.n >= MIN_CVAR_ROLLOUTS and cvar >= 0.0:
                    gate = "CVAR"
            if gate is not None:
                epsilon = self.epsilon if gate == "PDS" else 0.0
                region_fields = {}
                if region is not None:
                    region_fields = {
                        "weight_region_type": "MDN_WX",
                        "certification_context": tuple(float(v) for v in view.context),
                        "mdn_alpha": tuple(float(v) for v in view.alpha),
                        "wx_support_directions": tuple(tuple(float(v) for v in row) for row in basis),
                        "wx_support_values": tuple(float(v) for v in region),
                    }
                if gate == "CVAR":
                    gate_fields = {
                        "admission_margin": cvar,
                        "confidence_level": None,
                        "lower_bound": None,
                        "cvar_level": CVAR_LEVEL,
                        "cvar_value": cvar,
                        "cvar_seed": cvar_seed,
                        "cvar_weight_samples": CVAR_WEIGHT_SAMPLES,
                        "cvar_outcomes": tuple(tuple(float(v) for v in row) for row in outcomes),
                    }
                else:
                    gate_fields = {
                        "admission_margin": bound + epsilon,
                        "confidence_level": stats.confidence,
                        "lower_bound": bound,
                    }
                certificates.append(Certificate(
                    skill_id=skill_id,
                    gate_type=gate,
                    delta_r=stats.mean_delta_r,
                    delta_n=stats.mean_delta_n,
                    epsilon=epsilon,
                    timestamp=created,
                    seed=self.model_seeds[0],
                    gamma=self.gamma,
                    baseline_id=PROTECTED_WAIT.option_id,
                    environment=self.model.metadata["environment_id"],
                    episode_length=horizon,
                    version="1.0",
                    domain_id=schema.domain_id,
                    motive_schema_version=schema.motive_schema_version,
                    motive_names=schema.motive_names,
                    context_id=label,
                    n_rollouts=stats.n,
                    rollout_seeds=self.model_seeds,
                    return_scale=return_scale(self.gamma, horizon),
                    evidence_ref=f"decision-evidence#{label}",
                    **region_fields,
                    **gate_fields,
                ))
            assessments.append(Assessment(
                option_id=option.option_id,
                gate=gate,
                mean_delta_r=stats.mean_delta_r,
                mean_delta_n=stats.mean_delta_n,
                lower_bound=bound,
                mean_option_steps=float(np.mean([p.candidate.option_steps for p in pairs])),
                score=score,
                mean_raw_r=mean_raw_r,
                mean_raw_n=mean_raw_n,
                mean_baseline_r=mean_baseline_r,
                mean_baseline_n=mean_baseline_n,
                robust_score=robust_score,
                baseline_robust_score=baseline_robust_score,
                cvar=cvar,
            ))
        return assessments, certificates, evidence

    def select(
        self,
        certificates: list[Certificate],
        view: WeightView,
        assessments: list[Assessment],
    ) -> tuple[str | None, float | None]:
        """The admitted option with the highest score, through the skill library."""
        lookup = {option.option_id: option for option in self.options}
        library = SkillLibrary(schema=VILLAGE_SYNTHETIC_OBJECTIVE_SCHEMA)
        for cert in certificates:
            if not add_certified(library, cert, lookup[cert.skill_id.split("@")[0]].new_run):
                raise RuntimeError(f"the skill library refused certificate {cert.skill_id!r} that the gate admitted")
        region = view.support_values
        admissible = library.query_admissible(
            view.weights,
            support_directions=None if region is None else make_basis_query_directions(len(view.weights)),
            support_values=region,
            schema=VILLAGE_SYNTHETIC_OBJECTIVE_SCHEMA,
            current_alpha=view.alpha,
        )
        if not admissible:
            return None, None
        if self.selection_rule == "robust_raw":
            assessment_by_id = {assessment.option_id: assessment for assessment in assessments}
            ranked: list[tuple[str, float]] = []
            for entry in admissible:
                skill_id = entry.certificate.skill_id
                option_id = skill_id.split("@")[0]
                assessment = assessment_by_id.get(option_id)
                if assessment is None:
                    raise RuntimeError(
                        f"admissible option {option_id!r} has no matching assessment"
                    )
                ranked.append((option_id, assessment.robust_score))
            option_id, robust_score = sorted(
                ranked,
                key=lambda item: (-item[1], item[0]),
            )[0]
            return option_id, robust_score
        records = [
            CandidateSkillRecord(
                skill_id=entry.certificate.skill_id,
                delta_r=entry.certificate.delta_r,
                delta_n=entry.certificate.delta_n,
                is_certified=True,
                gate_type=entry.certificate.gate_type,
            )
            for entry in admissible
        ]
        skill_id, score = select_best_candidate(records, view.weights)
        return skill_id.split("@")[0], score

    def run(
        self,
        seed: int,
        start: VillageState | None = None,
        world=None,
        reset_options: dict | None = None,
        on_choice: Callable[[Choice], None] | None = None,
        on_decision: Callable[[Decision], None] | None = None,
    ) -> NightResult:
        """Run one night in a world seeded with ``seed``.

        ``world`` executes the chosen options (a fresh simulator by default). It
        starts from ``start`` when given, or from ``reset_options`` for a world
        that restores snapshots; the two cannot be combined. ``on_choice`` is
        told each choice before its option runs, and ``on_decision`` each
        decision once its option has run, so a live display can show its
        effect; neither can change what happens.
        """
        if start is not None and reset_options is not None:
            raise ValueError("give either a start state or reset_options, not both")
        world = _EventLog(world if world is not None else VillageEnv())
        state, _ = world.reset(seed=seed, options={"state": start} if start is not None else reset_options)
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        decisions: list[Decision] = []
        audit: list[Certificate] = []
        evidence: list[dict] = []
        lookup = {option.option_id: option for option in self.options}

        mission = self.model.mission
        for index in range(self.max_decisions):
            if state.night_over(mission):
                break
            label = f"night-{seed}-tick-{state.world_tick}"
            view = self.grow_region(state, self.weight_model(state))
            assessments, certificates, pairs = self.assess(state, view, label, created, cvar_seed=index)
            audit.extend(certificates)
            evidence.extend(pairs)
            if self.gated:
                chosen_id, score = self.select(certificates, view, assessments)
            else:
                chosen_id, score = _best_assessed(assessments, self.selection_rule)
            situation = partition_of(state)
            baseline_robust_score = None
            if chosen_id is not None:
                chosen_assessment = next(
                    (a for a in assessments if a.option_id == chosen_id),
                    None,
                )
                if chosen_assessment is not None:
                    baseline_robust_score = chosen_assessment.baseline_robust_score
            if _should_wait(self.selection_rule, score, baseline_robust_score):
                chosen, chosen_id = PROTECTED_WAIT, PROTECTED_WAIT.option_id
            else:
                chosen = lookup[chosen_id]
            if on_choice is not None:
                on_choice(Choice(
                    index=index,
                    world_tick=state.world_tick,
                    partition=situation,
                    weights=tuple(float(w) for w in view.weights),
                    assessments=tuple(assessments),
                    chosen=chosen_id,
                    score=score,
                    support_values=None if view.support_values is None
                    else tuple(float(v) for v in view.support_values),
                    selection_rule=self.selection_rule,
                ))
            run = chosen.new_run(state, mission)
            if chosen is PROTECTED_WAIT:
                max_steps = self.wait_steps

                def run_ends(obs, info, situation=situation):
                    return partition_of(obs) != situation
            else:
                max_steps = chosen.max_steps

                def run_ends(obs, info, run=run):
                    return run.done(obs)

            world.events, world.payoff = [], 0.0
            executor = SkillExecutor(
                env=world,
                policy_fn=run.act,
                gamma=self.gamma,
                max_steps=max_steps,
                stop_fn=run_ends,
                strict=True,
                verbose=False,
            )
            before = state
            result = executor.run_episode(initial_obs=state)
            state = world.env.state.copy()
            decisions.append(Decision(
                index=index,
                world_tick=before.world_tick,
                partition=situation,
                weight_source=view.source,
                weights=tuple(float(w) for w in view.weights),
                support_values=None if view.support_values is None else tuple(float(v) for v in view.support_values),
                assessments=tuple(assessments),
                chosen=chosen_id,
                score=score,
                steps=result.steps,
                payoff=world.payoff,
                events=tuple(world.events),
                phi_before=tuple(float(v) for v in phi(before)),
                phi_after=tuple(float(v) for v in phi(state)),
                selection_rule=self.selection_rule,
            ))
            if on_decision is not None:
                on_decision(decisions[-1])

        return NightResult(seed=seed, decisions=decisions, final_state=state, certificates=audit, evidence=evidence)
