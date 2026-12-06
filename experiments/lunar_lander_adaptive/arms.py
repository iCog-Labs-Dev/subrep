"""The arms of the LunarLander evaluation, built on the bridge without changing it.

Every MetaMo-driven arm runs the demo's own loop (`run_loop`) with a governor
and a controller; they differ only where the arm says:

  adaptive                         MetaMo's weights and budgets; best admitted score
  fixed                            MetaMo's starting signal, held
  adaptive_weights_fixed_budgets   MetaMo's weights; the fixed eps and alpha
  fixed_weights_adaptive_budgets   the fixed weights; MetaMo's eps and alpha
  random_certified                 MetaMo; uniform among the admitted
  no_certification                 MetaMo's weights; best score among ALL candidates,
                                   no gates and no task-failure guard

The policy arms fly one rule from the episode cache, with no MetaMo and no gates:

  random_candidate   uniform among the candidates
  baseline_policy    always the noop baseline
  ppo                always the PPO pilot

In the two mixed arms MetaMo still appraises every flown outcome with its own
weights and is stepped as usual; only the signal SubRep certifies and selects
with is overridden.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from bridge.controller import MetaMoController
from bridge.protocol import GovernorSignal, SkillOutcome
from env.lunar_lander_rollout import NOOP_BASELINE
from library.skill_selector import score_skill_entry

METAMO_ARMS = (
    "adaptive",
    "fixed",
    "adaptive_weights_fixed_budgets",
    "fixed_weights_adaptive_budgets",
    "random_certified",
    "no_certification",
)
POLICY_ARMS = ("random_candidate", "baseline_policy", "ppo")
ARMS = METAMO_ARMS + POLICY_ARMS
# The arms whose governor is MetaMo: each step's signal depends on the outcomes
# of the steps before it, so the arm's steps form one connected sequence. The
# fixed arm holds its signal whatever happens, and the policy arms have no
# governor, so their steps depend only on their own seeds.
FEEDBACK_ARMS = tuple(arm for arm in METAMO_ARMS if arm != "fixed")


class OverriddenSignal:
    """MetaMo's governor with part of its signal replaced by fixed values.

    `keep="weights"` keeps MetaMo's weights and fixes eps and alpha;
    `keep="budgets"` keeps MetaMo's eps and alpha and fixes the weights.
    Stepping, the modulators and the last stimulus are MetaMo's own.
    """

    def __init__(self, inner: Any, fixed: GovernorSignal, keep: str) -> None:
        if keep not in ("weights", "budgets"):
            raise ValueError(f"keep must be 'weights' or 'budgets', got {keep!r}")
        self.inner = inner
        self.fixed = fixed
        self.keep = keep

    def signal(self) -> GovernorSignal:
        live = self.inner.signal()
        if self.keep == "weights":
            return GovernorSignal(
                weights=np.asarray(live.weights, dtype=np.float64).copy(),
                pds_epsilon=self.fixed.pds_epsilon,
                cvar_tail_level=self.fixed.cvar_tail_level,
            )
        return GovernorSignal(
            weights=np.asarray(self.fixed.weights, dtype=np.float64).copy(),
            pds_epsilon=live.pds_epsilon,
            cvar_tail_level=live.cvar_tail_level,
        )

    def step(self, outcome: SkillOutcome) -> GovernorSignal:
        self.inner.step(outcome)
        return self.signal()

    def modulator_summary(self) -> Dict[str, float]:
        return self.inner.modulator_summary()

    @property
    def last_stimulus(self) -> Any:
        return self.inner.last_stimulus


class RandomCertifiedController(MetaMoController):
    """Selects uniformly among the admitted skills instead of by score.

    Step k draws from `numpy.random.default_rng(random_seed + k)` over the
    admitted skills in skill-id order, so a pick does not depend on run order.
    """

    def __init__(self, *args: Any, random_seed: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.random_seed = int(random_seed)

    def select(self, records: Sequence[Any], signal: GovernorSignal) -> Tuple[Optional[str], Optional[float]]:
        admitted = sorted(
            (r for r in records if getattr(r, "is_certified", False)), key=lambda r: r.skill_id
        )
        if not admitted:
            return None, None
        rng = np.random.default_rng(self.random_seed + self._step_index)
        chosen = admitted[int(rng.integers(len(admitted)))]
        return chosen.skill_id, float(score_skill_entry(chosen, signal.weights))


class NoCertificationController(MetaMoController):
    """Every candidate counts as admitted, so the unchanged `select()` scores them all.

    The real gates still run, and their verdicts are kept per step in
    `gate_verdicts` (skill_id -> admitted), to be recorded beside the arm's
    own decisions. `last_records` holds the all-admitted list, because the
    loop reads each step's decisions from it.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.gate_verdicts: List[Dict[str, bool]] = []

    def certify(self, **kwargs: Any) -> List[Any]:
        real = super().certify(**kwargs)
        self.gate_verdicts.append({r.skill_id: bool(r.is_certified) for r in real})
        everything = [r if r.is_certified else replace(r, is_certified=True) for r in real]
        self.last_records = everything
        return everything


def policy_arm_steps(
    episodes: Any,
    seeds: Sequence[int],
    offset: int,
    choose: Callable[[int, int], str],
    episode_result: Callable[[Dict[str, Any]], str],
) -> List[Dict[str, Any]]:
    """Fly `choose(step, seed)` on every step from seed + offset; no MetaMo, no gates."""
    steps = []
    for index, seed in enumerate(seeds):
        skill_id = choose(index, seed)
        delta_r, delta_n, info = episodes.execute(skill_id, seed + offset)
        step: Dict[str, Any] = {"step": index, "seed": seed}
        if offset:
            step["execution_seed"] = seed + offset
        step.update({
            "selected": skill_id,
            "flown_skill_id": skill_id,
            "result": episode_result(info),
            "flown_delta_r": float(delta_r),
            "flown_delta_n": [float(v) for v in delta_n],
            "flown_steps": int(info["steps"]),
        })
        steps.append(step)
    return steps


def policy_chooser(arm: str, candidate_ids: Sequence[str], random_seed: int, ppo_skill: str):
    """The rule a policy arm flies."""
    if arm == "baseline_policy":
        return lambda index, seed: NOOP_BASELINE.skill_id
    if arm == "ppo":
        if ppo_skill not in candidate_ids:
            raise ValueError(f"the ppo arm's skill {ppo_skill!r} is not a candidate: {list(candidate_ids)}")
        return lambda index, seed: ppo_skill
    if arm == "random_candidate":
        pool = sorted(c for c in candidate_ids if c != NOOP_BASELINE.skill_id)
        return lambda index, seed: pool[int(np.random.default_rng(random_seed + index).integers(len(pool)))]
    raise ValueError(f"not a policy arm: {arm!r}")
