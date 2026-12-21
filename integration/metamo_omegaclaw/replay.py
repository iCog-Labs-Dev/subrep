"""Explanation requests from the recorded decisions of a LunarLander run.

Two runs record their decisions per arm, as `<run>/<mode>/<arm>.json`:

* the direct mapping's evaluation (experiments/lunar_lander_adaptive/
  run_evaluation.py), whose arms all run the direct mapping;
* the comparison of the direct mapping and the MDN mode
  (experiments/lunar_lander_mdn/run_comparison.py), whose `mdn`,
  `mdn_full_simplex` and `mdn_selection` arms run the MDN mode
  (bridge/mdn_controller.py) and whose `direct` and `fixed` arms run the
  direct mapping.

Replaying those steps asks OmegaClaw to explain decisions SubRep already made,
with no new flights.

Only the arms that select by score are replayed. `random_certified` picks an
admitted skill at random and `no_certification` treats every candidate as
admitted, so neither decision is the best score among the admitted skills that
the contract checks against.

An MDN-mode record holds each candidate's gate verdicts and admission route,
but not its CVaR value. `CvarRecomputer` computes a CVaR admission's value
again, with the gate and the sample seed the run derived, and refuses a value
that disagrees with the recorded verdict.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from integration.omegaclaw.contracts import CvarEvidence, RecommendationOutcome, RecommendationRequest
from .requests import (
    DIRECT_MODE,
    LUNAR_LANDER_OBJECTIVES,
    MDN_MODE,
    MdnCertification,
    build_request,
    candidates_from_step,
    task_context,
)

# The direct mapping's evaluation.
REPLAY_ARMS = (
    "adaptive",
    "fixed",
    "adaptive_weights_fixed_budgets",
    "fixed_weights_adaptive_budgets",
)
# The comparison: the arms in the MDN mode, then those in the direct mapping.
MDN_ARMS = ("mdn", "mdn_full_simplex", "mdn_selection")
COMPARISON_ARMS = (*MDN_ARMS, "direct", "fixed")
MODES = ("same_seed", "held_out")


@dataclass(frozen=True)
class ReplayItem:
    """One recorded decision and its request."""

    arm: str
    mode: str
    step: int
    decision_seed: int
    flight_seed: int
    selected: Optional[str]
    cvar_tail_level: float
    request: RecommendationRequest


class CvarRecomputer:
    """A recorded CVaR admission's evidence, computed again as the run computed it.

    The run's pipeline draws each candidate's CVaR samples from a seed it
    derives from its `cvar_seed`, the start and the skill id
    (utils/mdn_runtime_pipeline.py). A pipeline configured the same way derives
    the same seed; the CVaR gate then gives the same value from the recorded
    deltas, the MDN's concentration and MetaMo's tail level.

    Args:
        cvar_seed: the run's CVaR seed (the comparison's torch seed).
        cvar_samples: the run's CVaR sample count.
        observation_size: how many leading entries of psi are the start
            observation, the certificate key the seed is derived from.
    """

    def __init__(self, *, cvar_seed: int, cvar_samples: int, observation_size: int) -> None:
        from utils.mdn_runtime_pipeline import RuntimeCertificationPipeline, RuntimePipelineConfig
        from utils.weight_set_store import WeightSetStore

        self.cvar_samples = int(cvar_samples)
        self.observation_size = int(observation_size)
        # Only the seed derivation is used: no gate runs here, so no model is needed.
        self._pipeline = RuntimeCertificationPipeline(
            model=None,
            weight_store=WeightSetStore(num_objectives=len(LUNAR_LANDER_OBJECTIVES)),
            config=RuntimePipelineConfig(
                gate_type="PDS",
                use_cvar=True,
                cvar_samples=self.cvar_samples,
                train_support_after_certify=False,
                pds_over_full_simplex=True,
                cvar_seed=int(cvar_seed),
            ),
        )

    @classmethod
    def for_run(cls, run_dir: str | Path) -> "CvarRecomputer":
        """The recomputer for a comparison run, from the settings its run_info.json records."""
        from demo.run_lunar_lander_metamo import OBS_DIM

        info_path = Path(run_dir) / "run_info.json"
        if not info_path.is_file():
            raise ValueError(f"{info_path} is missing: its settings give the CVaR seed and sample count")
        settings = json.loads(info_path.read_text(encoding="utf-8"))["settings_content"]
        return cls(
            cvar_seed=int(settings["torch_seed"]),
            cvar_samples=int(settings["cvar_samples"]),
            observation_size=OBS_DIM,
        )

    def seed(self, step: Mapping[str, Any], skill_id: str) -> int:
        observation = step["psi"][: self.observation_size]
        key = self._pipeline.weight_store.context_key(observation)
        return int(self._pipeline._cvar_seed_for(key, skill_id))

    def evidence(self, step: Mapping[str, Any], candidate: Mapping[str, Any]) -> CvarEvidence:
        """The CVaR evidence of one recorded CVaR admission.

        Raises:
            ValueError: the recorded verdicts do not say CVaR alone admitted
                it, or the value computed again is negative, so it disagrees
                with the run.
        """
        import numpy as np

        from certification.cvar_test import CVaRGate

        skill_id = candidate["skill_id"]
        verdicts = candidate.get("gate_verdicts") or {}
        if not (verdicts.get("cvar") and not verdicts.get("pds")):
            raise ValueError(
                f"step {step['step']} {skill_id!r} has the CVAR route but verdicts {verdicts}"
            )
        tail_level = float(step["signal"]["alpha"])
        seed = self.seed(step, skill_id)
        value = CVaRGate(confidence=tail_level, n_samples=self.cvar_samples).get_cvar(
            candidate["delta_r"],
            np.asarray(candidate["delta_n"], dtype=np.float64),
            np.asarray(step["mdn"]["concentration"], dtype=np.float64),
            seed=seed,
        )
        if value < 0.0:
            raise ValueError(
                f"step {step['step']} {skill_id!r}: the CVaR value computed again, {value!r}, "
                "is negative, but the run admitted it by CVaR"
            )
        return CvarEvidence(
            cvar_value=float(value),
            cvar_confidence=tail_level,
            cvar_samples=self.cvar_samples,
            cvar_seed=seed,
        )


def load_arm(run_dir: str | Path, mode: str, arm: str) -> dict[str, Any]:
    """The recorded steps of one arm in one mode."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    path = Path(run_dir) / mode / f"{arm}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def certification_for(arm: str, step: Mapping[str, Any]) -> Optional[MdnCertification]:
    """What the gates checked on a recorded step: None for the direct mapping and refused steps."""
    from bridge.mdn_controller import MDN_MODES

    prediction = step.get("mdn")
    if arm not in MDN_MODES or prediction is None or prediction["refused"]:
        return None
    return MdnCertification(
        psi=step["psi"],
        concentration=prediction["concentration"],
        support=prediction["support"],
        region=MDN_MODES[arm]["region"],
        cvar=MDN_MODES[arm]["cvar"],
    )


def replay_requests(
    arm_record: Mapping[str, Any],
    *,
    objective_ids: Sequence[str] = LUNAR_LANDER_OBJECTIVES,
    seeds: Optional[Iterable[int]] = None,
    cvar: Optional[CvarRecomputer] = None,
) -> list[ReplayItem]:
    """One request per recorded step, optionally only for the given decision seeds.

    Args:
        cvar: computes CVaR admissions again; needed only when a replayed step
            admitted a skill by CVaR alone.

    Raises:
        ValueError: the arm does not select by score, a step has no PDS
            tolerance (a run without the epsilon scale), a requested seed is
            not in the record, or a CVaR admission cannot be computed again.
        DecisionMismatch: a request's decision differs from the recorded pick.
    """
    arm = arm_record["arm"]
    mode = arm_record["mode"]
    if arm not in REPLAY_ARMS and arm not in COMPARISON_ARMS:
        raise ValueError(
            f"arm {arm!r} does not select the best-scoring admitted skill; "
            f"only {REPLAY_ARMS} and {COMPARISON_ARMS} can be replayed"
        )
    steps = list(arm_record["steps"])
    if seeds is not None:
        wanted = [int(seed) for seed in seeds]
        by_seed = {int(step["seed"]): step for step in steps}
        missing = [seed for seed in wanted if seed not in by_seed]
        if missing:
            raise ValueError(f"decision seeds {missing} are not in the {arm} {mode} record")
        steps = [by_seed[seed] for seed in wanted]

    items = []
    for step in steps:
        if step.get("pds_tolerance") is None:
            raise ValueError(
                f"step {step['step']} has no pds_tolerance: replay needs a run with the epsilon scale"
            )
        decision_seed = int(step["seed"])
        # The evaluation records "execution_seed" on held-out steps, the comparison "flight_seed".
        flight_seed = int(step.get("execution_seed", step.get("flight_seed", decision_seed)))
        signal = step["signal"]
        certification = certification_for(arm, step)
        in_mdn_mode = arm in MDN_ARMS
        context = task_context(
            decision_step=step["step"],
            decision_seed=decision_seed,
            flight_seed=flight_seed,
            pds_epsilon=signal["epsilon"],
            pds_tolerance=step["pds_tolerance"],
            modulators=step.get("modulators"),
            mode=MDN_MODE if in_mdn_mode else DIRECT_MODE,
            prediction_refused=bool(step["mdn"]["refused"]) if in_mdn_mode else None,
            cvar_tail_level=signal["alpha"] if certification is not None and certification.cvar else None,
        )

        def evidence(candidate: Mapping[str, Any], _step: Mapping[str, Any] = step) -> CvarEvidence:
            if cvar is None:
                raise ValueError(
                    f"step {_step['step']} admitted {candidate['skill_id']!r} by CVaR alone; "
                    "replaying it needs a CvarRecomputer"
                )
            return cvar.evidence(_step, candidate)

        request = build_request(
            objective_ids=objective_ids,
            weights=signal["weights"],
            tolerance=step["pds_tolerance"],
            candidates=candidates_from_step(step, cvar_evidence=evidence),
            selected_skill_id=step["selected"],
            task_context=context,
            request_id=f"lunar-{mode}-{arm}-seed{decision_seed}",
            certification=certification,
        )
        items.append(
            ReplayItem(
                arm=arm,
                mode=mode,
                step=int(step["step"]),
                decision_seed=decision_seed,
                flight_seed=flight_seed,
                selected=step["selected"],
                cvar_tail_level=float(signal["alpha"]),
                request=request,
            )
        )
    return items


def explain(
    items: Sequence[ReplayItem],
    recommend: Callable[[RecommendationRequest], RecommendationOutcome],
) -> list[dict[str, Any]]:
    """Ask for each explanation in turn; one result per item, in the shape `demo.summarize` reads."""
    results = []
    for item in items:
        started = perf_counter()
        outcome = recommend(item.request)
        results.append(
            {
                "scenario": f"{item.arm}/{item.mode}/seed{item.decision_seed}",
                "arm": item.arm,
                "mode": item.mode,
                "step": item.step,
                "decision_seed": item.decision_seed,
                "flight_seed": item.flight_seed,
                "subrep_selected": item.selected,
                "cvar_tail_level": item.cvar_tail_level,
                "gate_types": {s.skill_id: s.gate_type for s in item.request.admitted_skills},
                "evidence_label": item.request.evidence_label,
                "latency_seconds": perf_counter() - started,
                "advisory_concern_codes": advisory_codes(outcome),
                "outcome": outcome.to_dict(),
            }
        )
    return results


def advisory_codes(outcome: RecommendationOutcome) -> list[str]:
    """The codes of the advisory concerns in an accepted reply; recorded, never applied."""
    response = outcome.response or {}
    return [concern["code"] for concern in response.get("advisory_concerns") or ()]
