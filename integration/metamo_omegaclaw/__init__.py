"""SubRep decisions from the MetaMo loop on MO-LunarLander, explained by OmegaClaw.

MetaMo sets the weights and budgets, or, in the MDN mode, the MDN predicts the
weights from MetaMo's state; SubRep certifies and selects, and OmegaClaw
explains the decision before the selected skill flies. OmegaClaw's reply is
fact-checked and logged; it never changes the decision.

* `requests`: one decision as one `RecommendationRequest`, in either mode.
* `replay`: requests from the recorded decisions of an evaluation or comparison run.
* `controller`: the live loop in either mode, asking for each explanation before the flight.
* `synthetic`: a deterministic stand-in for Omega, for runs without a language model.

Run `python -m integration.metamo_omegaclaw --help` for the run script.
"""

from .requests import (
    LUNAR_LANDER_OBJECTIVES,
    Candidate,
    DecisionMismatch,
    MdnCertification,
    build_request,
    candidates_from_records,
    candidates_from_step,
    task_context,
)
from .replay import (
    COMPARISON_ARMS,
    MDN_ARMS,
    REPLAY_ARMS,
    CvarRecomputer,
    ReplayItem,
    explain,
    load_arm,
    replay_requests,
)
from .controller import ExplainingController, ExplainingMdnController, ExplainingMixin, run_live
from .synthetic import GroupedSyntheticBackend

__all__ = [
    "COMPARISON_ARMS",
    "LUNAR_LANDER_OBJECTIVES",
    "MDN_ARMS",
    "REPLAY_ARMS",
    "Candidate",
    "CvarRecomputer",
    "DecisionMismatch",
    "ExplainingController",
    "ExplainingMdnController",
    "ExplainingMixin",
    "GroupedSyntheticBackend",
    "MdnCertification",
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
