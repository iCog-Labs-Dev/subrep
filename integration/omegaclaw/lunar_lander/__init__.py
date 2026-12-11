"""SubRep decisions from the MetaMo loop on MO-LunarLander, explained by OmegaClaw.

MetaMo sets the weights and budgets, SubRep certifies and selects, and OmegaClaw
explains the decision before the selected skill flies. OmegaClaw's reply is
fact-checked and logged; it never changes the decision.

* `requests`: one decision as one `RecommendationRequest`.
* `replay`: requests from the recorded decisions of an evaluation run.
* `controller`: the live loop, asking for each explanation before the flight.
* `synthetic`: a deterministic stand-in for Omega, for runs without a language model.

Run `python -m integration.omegaclaw.lunar_lander --help` for the run script.
"""

from .requests import (
    LUNAR_LANDER_OBJECTIVES,
    Candidate,
    DecisionMismatch,
    build_request,
    candidates_from_records,
    candidates_from_step,
    task_context,
)
from .replay import REPLAY_ARMS, ReplayItem, explain, load_arm, replay_requests
from .controller import ExplainingController, run_live
from .synthetic import GroupedSyntheticBackend

__all__ = [
    "LUNAR_LANDER_OBJECTIVES",
    "REPLAY_ARMS",
    "Candidate",
    "DecisionMismatch",
    "ExplainingController",
    "GroupedSyntheticBackend",
    "ReplayItem",
    "run_live",
    "build_request",
    "candidates_from_records",
    "candidates_from_step",
    "explain",
    "load_arm",
    "replay_requests",
    "task_context",
]
