"""
Skill Selector — strategy layer for choosing which skill to execute.

Sits on top of SkillLibrary and provides different selection strategies:

    Stage 3-4:   select_random()  — uniform random baseline
    Stage 5: select_by_payoff()   — greedy via SkillGenerator
    Stage 6: select_by_mdn()      — MDN-weighted contextual with W_x admissibility
"""

from __future__ import annotations
from typing import Optional
import numpy as np
import torch
from .skill_library import SkillLibrary
from .skill_metadata import SkillEntry
from utils.mdn_selection import alpha_to_mean_weights
from utils.support_geometry import make_basis_query_directions


def score_skill_entry(entry: SkillEntry, weight: np.ndarray) -> float:
    """Score a stored skill using the MDN scalarization delta_r + w^T delta_n."""
    w = np.asarray(weight, dtype=np.float64).reshape(-1)
    delta_n = np.asarray(entry.delta_n, dtype=np.float64)
    return float(entry.delta_r + np.dot(w, delta_n))


def select_best_skill_entry(
    entries: list[SkillEntry] | tuple[SkillEntry, ...],
    weight: np.ndarray,
) -> tuple[str, float]:
    """Select the highest-scoring stored skill with stable lexical tie-breaks."""
    if not entries:
        raise ValueError("select_best_skill_entry() requires at least one skill")

    best_entry = entries[0]
    best_score = score_skill_entry(best_entry, weight)
    for entry in entries[1:]:
        score = score_skill_entry(entry, weight)
        if score > best_score or (
            score == best_score and entry.skill_id < best_entry.skill_id
        ):
            best_entry = entry
            best_score = score

    return best_entry.skill_id, best_score


class SkillSelector:
    """
    Choose a skill from the library using a pluggable strategy.

    Attributes:
        library:   The SkillLibrary to select from.
        generator: Optional SkillGenerator for payoff-based selection (Stage 5).
        mdn:       Optional MotiveDecompositionNetwork for MDN selection (Stage 6).
        _rng:      Isolated random state — uses numpy's Generator API so
                   selections are reproducible with the same seed and never
                   interfere with other random generators in the pipeline.
    """

    def __init__(
        self,
        library: SkillLibrary,
        generator=None,
        mdn=None,
        seed: int = 42,
    ) -> None:
        """
        Initialize the selector.
        """
        self.library = library
        self.generator = generator
        self.mdn = mdn
        self._rng = np.random.default_rng(seed)


    def select_random(self, obs: np.ndarray) -> Optional[str]:
        """
        Uniformly random selection from all admitted skills.

        Args:
            obs: Current environment observation.
                 present for interface consistency with other selectors.
        """
        skills = self.library.get_admitted_skills()

        if not skills:
            return None

        # Build list of skill IDs then pick one uniformly at random.
        skill_ids = [s.skill_id for s in skills]
        idx = self._rng.integers(0, len(skill_ids))
        return skill_ids[idx]

    def select_by_payoff(self, obs: np.ndarray) -> Optional[str]:
        """
        Select the skill with the highest predicted payoff.

        Uses the SkillGenerator to predict (payoff, motives) for each skill,
        then picks the one with the highest scalar payoff.

        Args:
            obs: Current environment observation (8D for LunarLander).

        """
        raise NotImplementedError(
            "select_by_payoff() requires SkillGenerator integration(Stage 5). "
            "Use select_random() for the current baseline."
        )

    def select_by_mdn(self, obs: np.ndarray, *, cvar_tail_level: Optional[float] = None) -> Optional[str]:
        """Select the best admissible skill using MDN alpha and W_x support.

        The library check gets the MDN's current distribution and
        `cvar_tail_level`, the current risk level, so a stored CVaR skill is
        reused only while it still qualifies. A library holding a CVaR skill
        needs `cvar_tail_level`; without it this raises.
        """

        if self.mdn is None:
            raise ValueError(
                "select_by_mdn() requires a trained MotiveDecompositionNetwork"
            )

        # skip MDN inference when library is empty
        if self.library.count() == 0:
            return None

        if cvar_tail_level is None and self.library.has_cvar_skills():
            raise ValueError(
                "the library holds CVaR skills, so selection needs the current risk level: "
                "pass cvar_tail_level (the CVaR tail level in force now)"
            )

        obs_tensor = torch.tensor(
            np.asarray(obs, dtype=np.float32), dtype=torch.float32
        )

        with torch.no_grad():
            alpha, support_pred = self.mdn.forward_inference(obs_tensor)

        alpha_np = alpha.cpu().numpy()
        weight = alpha_to_mean_weights(alpha_np)
        support_values = support_pred.cpu().numpy()

        num_objectives = len(support_values)
        support_directions = make_basis_query_directions(num_objectives)

        admissible = self.library.query_admissible(
            current_weight=weight,
            support_directions=support_directions,
            support_values=support_values,
            mdn_alpha=alpha_np,
            cvar_confidence=cvar_tail_level,
        )

        if not admissible:
            return None

        selected_skill_id, _ = select_best_skill_entry(admissible, weight)
        return selected_skill_id
