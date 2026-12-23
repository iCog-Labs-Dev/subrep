"""A deterministic stand-in for Omega, for LunarLander decisions.

The OmegaClaw package's `SyntheticOmegaBackend` restates every exclusion in its own
sentence. A LunarLander decision can exclude all fourteen candidates, and that
reply then runs past the contract's explanation limit
(`contracts.MAX_EXPLANATION_CHARS`), so a correct decision would come back
`invalid_response`. This backend gives the same reply with the excluded skills
grouped by stage: one sentence per stage, whatever the number of candidates.

It calls no language model. Its replies test the request, the checks and the
audit path, not explanation quality.
"""

from __future__ import annotations

import json
from collections import defaultdict

from integration.omegaclaw.contracts import INTEGRATION_MODE, RESPONSE_SCHEMA_VERSION, SELECTION_BASIS
from integration.omegaclaw.metta_export import metta_to_payload


class GroupedSyntheticBackend:
    """Reply with SubRep's decision and its exclusions grouped by stage."""

    def complete(self, prompt: str, request_id: str, timeout_seconds: float) -> str:
        del timeout_seconds
        request = _request_from_prompt(prompt)
        if request["request_id"] != request_id:
            raise ValueError("prompt request_id does not match backend request_id")
        decision = request["subrep_decision"]
        exclusions = _grouped_exclusions(request["exclusions"])
        if decision["abstain"]:
            explanation = "No recommendation was made: SubRep admitted no skill on this start."
            refs = ["subrep_decision.reason_code"]
            selected = None
        else:
            selected = decision["selected_skill_id"]
            score = float(decision["selected_score"])
            runner = decision["runner_up_skill_id"]
            refs = ["subrep_decision.selected_score"]
            if runner is None:
                explanation = (
                    f"SubRep selected {selected} as the only admitted skill, with score {score:.3f}."
                )
            else:
                refs.append("subrep_decision.runner_up_score")
                explanation = (
                    f"SubRep selected {selected} with score {score:.3f}, ahead of {runner} "
                    f"at {float(decision['runner_up_score']):.3f}."
                )
            # A complete explanation gives each ranked skill's deltas (MISSING_SKILL_DELTAS).
            skills = request["explanation_evidence"]["skills"]
            if request["audit_only_certificate_evidence"]["skills"][selected]["gate_type"] == "CVAR":
                explanation += f" {selected} was admitted by CVaR after its base gate rejected it."
            for skill_id in (selected, runner):
                if skill_id is not None:
                    stated = " and ".join(
                        f"a {name} delta of {value:.4f}"
                        for name, value in skills[skill_id]["objective_deltas"].items()
                    )
                    explanation += f" {skill_id} has {stated}."
        return json.dumps(
            {
                "schema_version": RESPONSE_SCHEMA_VERSION,
                "request_id": request_id,
                "selected_skill_id": selected,
                "abstain": bool(decision["abstain"]),
                "mode": INTEGRATION_MODE,
                "selection_basis": SELECTION_BASIS,
                "explanation": explanation + exclusions,
                "evidence_refs": refs,
                "advisory_concerns": [],
            },
            sort_keys=True,
        )


def _grouped_exclusions(exclusions: list[dict]) -> str:
    """One sentence per stage, built from the first sentence of its description."""
    by_stage: dict[str, list[str]] = defaultdict(list)
    descriptions: dict[str, str] = {}
    for item in exclusions:
        by_stage[item["stage"]].append(item["skill_id"])
        descriptions[item["stage"]] = item["stage_description"].split(". ")[0].rstrip(".")
    sentences = []
    for stage in sorted(by_stage):
        ids = sorted(by_stage[stage])
        verb = "was" if len(ids) == 1 else "were"
        sentences.append(f" {', '.join(ids)} {verb} excluded: {descriptions[stage]}.")
    return "".join(sentences)


def _request_from_prompt(prompt: str) -> dict:
    """The request between its markers, written as JSON or as MeTTa."""
    for name, read in (("JSON", json.loads), ("METTA", metta_to_payload)):
        begin = f"SUBREP_REQUEST_{name}_BEGIN\n"
        end = f"\nSUBREP_REQUEST_{name}_END"
        if begin in prompt and end in prompt:
            payload = read(prompt.split(begin, 1)[1].split(end, 1)[0])
            break
    else:
        raise ValueError("prompt does not contain the SubRep request markers")
    if not isinstance(payload, dict):
        raise ValueError("embedded request must be a JSON object")
    return payload
