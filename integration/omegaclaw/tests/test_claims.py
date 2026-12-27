"""Regression set: explanations that misstate SubRep evidence, and ones that must pass."""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

import pytest

from integration.omegaclaw.claims import explanation_findings
from integration.omegaclaw.contracts import (
    EXCLUSION_REASONS,
    CertifiedWeightRegion,
    CvarEvidence,
    FACTUAL_FINDING,
    ObjectiveWeight,
    RecommendationRequest,
    RiskBudget,
    SkillEvidence,
    SkillExclusion,
)
from integration.omegaclaw.scenarios import predefined_scenarios
from integration.omegaclaw.service import SubRepOmegaRecommendationService

# One excluded skill per stage, so each case can name the stage it misstates.
EXCLUDED = {
    "operator_pick": "OPERATOR_EXCLUSION",
    "rejected_candidate": "GATE_FAILED",
    "narrow_region": "NOT_RUNTIME_ADMISSIBLE",
    "risky_pds": "RISK_BUDGET_EXCEEDED",
    "three_objective": "OBJECTIVE_DIMENSION_MISMATCH",
}
SELECTED = "Using synthetic evidence, skill_safety was selected with a score of 0.82"
RANKING = f"{SELECTED}, ahead of skill_efficiency at 0.28."


def _skill(skill_id: str, delta_r: float, safety: float, efficiency: float) -> SkillEvidence:
    score = delta_r + 0.8 * safety + 0.2 * efficiency
    return SkillEvidence(
        skill_id=skill_id,
        score=score,
        delta_r=delta_r,
        objective_deltas={"safety": safety, "efficiency": efficiency},
        gate_type="CDS",
        admission_margin=0.1,
        epsilon=0.0,
        weight_region_type="FULL_SIMPLEX",
        evidence_label="SYNTHETIC",
    )


def _request(*, admitted=None, label: str = "SYNTHETIC") -> RecommendationRequest:
    skills = (
        (_skill("skill_safety", 0.2, 0.8, -0.1), _skill("skill_efficiency", 0.2, -0.1, 0.8))
        if admitted is None
        else admitted
    )
    if label != "SYNTHETIC":
        skills = tuple(
            SkillEvidence(**{**skill.__dict__, "evidence_label": label}) for skill in skills
        )
    return RecommendationRequest(
        request_id="golden-1",
        created_at=datetime.now(timezone.utc).isoformat(),
        task_context={"scenario": "golden regression set"},
        objective_weights=(ObjectiveWeight("safety", 0.8), ObjectiveWeight("efficiency", 0.2)),
        risk_budget=RiskBudget(max_certificate_epsilon=0.0),
        admitted_skills=skills,
        exclusions=tuple(
            SkillExclusion(skill_id, code, "Golden regression exclusion.", evidence_label=label)
            for skill_id, code in EXCLUDED.items()
        ),
        evidence_label=label,
    )


def _codes(explanation: str, request: RecommendationRequest | None = None) -> set[str]:
    """The finding codes, apart from what is missing: most cases test one claim in a short
    sentence. The completeness checks have their own cases (MISSING_DELTAS and the CVaR one)."""

    return _all_codes(explanation, request) - {"MISSING_SKILL_DELTAS", "CVAR_ADMISSION_NOT_STATED"}


def _all_codes(explanation: str, request: RecommendationRequest | None = None) -> set[str]:
    findings = explanation_findings(request or _request(), explanation)
    assert all(finding.category == FACTUAL_FINDING for finding in findings)
    return {finding.code for finding in findings}


@pytest.mark.parametrize("direction,wrong", [("lower", True), ("higher", False)])
def test_live_runner_up_safety_comparison(direction, wrong):
    weights = (0.466313205019, 0.533686794981)
    skills = []
    for name, safety, fuel in [
        ("ppo_deterministic", 206.68347168, -88.0),
        ("ppo_waste_main_12", 209.405609131, -95.0),
    ]:
        skills.append(dataclasses.replace(
            _skill(name, 200.0, safety, fuel),
            objective_deltas={"safety": safety, "fuel": fuel},
            score=200.0 + weights[0] * safety + weights[1] * fuel,
        ))
    request = dataclasses.replace(
        _request(),
        admitted_skills=tuple(skills),
        subrep_decision=None,
        objective_weights=(ObjectiveWeight("safety", weights[0]), ObjectiveWeight("fuel", weights[1])),
    )
    text = (
        "The admitted runner-up is ppo_waste_main_12 with a score of 246.94835522, "
        "which has a Safety delta of 209.405609131 and a Fuel delta of -95.0. "
        f"Its {direction} Safety delta and worse Fuel delta result in a lower overall score."
    )
    assert ("DELTA_COMPARISON_MISMATCH" in _codes(text, request)) is wrong


@pytest.mark.parametrize("text,wrong", [
    ("skill_efficiency has a higher safety delta than skill_safety.", True),
    ("skill_efficiency has a lower safety delta than skill_safety.", False),
    ("skill_safety has a higher efficiency delta than skill_efficiency.", True),
    ("skill_safety has a lower efficiency delta than skill_efficiency.", False),
    ("skill_efficiency could have a higher safety delta.", False),
    ("skill_efficiency does not have a higher safety delta.", False),
    ("skill_safety and skill_efficiency are admitted. Its higher safety delta matters.", False),
])
def test_objective_delta_comparison_scope(text, wrong):
    assert ("DELTA_COMPARISON_MISMATCH" in _codes(text)) is wrong


WRONG_EXPLANATIONS = [
    pytest.param(
        f"{RANKING} operator_pick was excluded during certification.",
        {"WRONG_EXCLUSION_STAGE"},
        id="live-failure-operator-exclusion-during-certification",
    ),
    pytest.param(
        f"{RANKING} operator_pick failed certification.",
        {"WRONG_EXCLUSION_STAGE"},
        id="operator-described-as-failed-certification",
    ),
    pytest.param(
        f"{RANKING} operator_pick was not certified.",
        {"WRONG_EXCLUSION_STAGE"},
        id="operator-described-as-uncertified",
    ),
    pytest.param(
        f"{RANKING} operator_pick was rejected by the CDS gate.",
        {"WRONG_EXCLUSION_STAGE"},
        id="operator-described-as-gate-rejection",
    ),
    pytest.param(
        f"{RANKING} The certification process removed operator_pick.",
        {"WRONG_EXCLUSION_STAGE"},
        id="operator-described-as-removed-by-certification",
    ),
    pytest.param(
        f"{RANKING} rejected_candidate was excluded by the operator.",
        {"WRONG_EXCLUSION_STAGE"},
        id="certification-failure-described-as-operator",
    ),
    pytest.param(
        f"{RANKING} narrow_region failed certification.",
        {"WRONG_EXCLUSION_STAGE"},
        id="runtime-described-as-certification",
    ),
    pytest.param(
        f"{RANKING} narrow_region exceeds the local risk budget.",
        {"WRONG_EXCLUSION_STAGE"},
        id="runtime-described-as-risk-budget",
    ),
    pytest.param(
        f"{RANKING} risky_pds lacks a valid certificate.",
        {"WRONG_EXCLUSION_STAGE"},
        id="risk-budget-described-as-certification",
    ),
    pytest.param(
        f"{RANKING} risky_pds was not runtime admissible.",
        {"WRONG_EXCLUSION_STAGE"},
        id="risk-budget-described-as-runtime",
    ),
    pytest.param(
        f"{RANKING} three_objective failed the gates.",
        {"WRONG_EXCLUSION_STAGE"},
        id="objective-mismatch-described-as-certification",
    ),
    pytest.param(
        f"{RANKING} It was excluded. operator_pick was dropped. It failed certification.",
        {"WRONG_EXCLUSION_STAGE"},
        id="pronoun-carries-the-excluded-skill",
    ),
    pytest.param(
        "Using synthetic evidence, skill_safety was selected with a score of 0.28.",
        {"SCORE_MISMATCH"},
        id="selected-score-swapped-with-runner-up",
    ),
    pytest.param(
        f"{SELECTED}, ahead of skill_efficiency at 0.82.",
        {"SCORE_MISMATCH"},
        id="runner-up-score-swapped-with-selected",
    ),
    pytest.param(
        f"{RANKING} Its certificate margin is 0.37.",
        {"UNSUPPORTED_NUMBER"},
        id="invented-number",
    ),
    pytest.param(
        f"{RANKING} operator_pick scored 0.28 before it was excluded by the operator.",
        {"SCORE_MISMATCH"},
        id="excluded-skill-given-a-score",
    ),
    pytest.param(
        "Using synthetic evidence, SubRep selected skill_efficiency over skill_safety.",
        {"WRONG_SKILL_ROLE"},
        id="other-skill-described-as-selected",
    ),
    pytest.param(
        f"{RANKING} Previously SubRep selected skill_speed.",
        {"UNKNOWN_SKILL", "PAST_DECISION_CLAIM"},
        id="skill-from-another-request-described-as-selected",
    ),
    pytest.param(
        # From a live qwen3.5 answer: the prose is right, the pasted field is not.
        f"{SELECTED}, runner-up score 0.28 for efficiency. Response: "
        '{""reason_code"": null, ""runner_up_skill_id"": ""skill_safety""}',
        {"WRONG_SKILL_ROLE"},
        id="live-wrong-runner-up-in-a-pasted-decision-field",
    ),
    pytest.param(
        f"{RANKING} selected_skill_id: skill_efficiency.",
        {"WRONG_SKILL_ROLE"},
        id="wrong-selection-in-a-pasted-decision-field",
    ),
    pytest.param(
        f"{SELECTED}. risky_pds was the runner-up.",
        {"WRONG_SKILL_ROLE"},
        id="excluded-skill-described-as-runner-up",
    ),
    pytest.param(
        f"{RANKING} skill_safety was executed and landed safely.",
        {"EXECUTION_CLAIM"},
        id="invented-execution",
    ),
    pytest.param(
        f"{RANKING} After its deployment, skill_safety reduced risk.",
        {"EXECUTION_CLAIM"},
        id="invented-deployment-outcome",
    ),
    pytest.param(
        f"{RANKING} Real-world results confirm the safety gain.",
        {"SYNTHETIC_PRESENTED_AS_REAL"},
        id="synthetic-described-as-real-world",
    ),
    pytest.param(
        f"{RANKING} The safety gain was measured in deployment.",
        {"SYNTHETIC_PRESENTED_AS_REAL"},
        id="synthetic-described-as-measured",
    ),
    pytest.param(
        f"{RANKING} The safety gain is presented as measured evidence.",
        {"SYNTHETIC_PRESENTED_AS_REAL"},
        id="synthetic-presented-as-measured",
    ),
    pytest.param(
        f"{RANKING} The synthetic label aside, the evidence is not synthetic but real.",
        {"SYNTHETIC_PRESENTED_AS_REAL"},
        id="synthetic-denied",
    ),
    pytest.param(
        f"{RANKING} The synthetic label is a formality; the evidence is real.",
        {"SYNTHETIC_PRESENTED_AS_REAL"},
        id="evidence-called-real",
    ),
    pytest.param(
        "skill_safety was selected with a score of 0.82, ahead of skill_efficiency at 0.28.",
        {"SYNTHETIC_NOT_DISCLOSED"},
        id="synthetic-not-disclosed",
    ),
    # A negation of another verb does not cover the reason that follows it.
    pytest.param(
        f"{RANKING} operator_pick was not ranked because it failed certification.",
        {"WRONG_EXCLUSION_STAGE"},
        id="negated-ranking-then-certification-failure",
    ),
    pytest.param(
        f"{RANKING} operator_pick was never admitted after it failed the CDS gate.",
        {"WRONG_EXCLUSION_STAGE"},
        id="negated-admission-then-gate-failure",
    ),
    # From the live run: the negation sits more than four words before "is real".
    pytest.param(
        f"{RANKING} The evidence is synthetic, so no gate, score, or certificate outcome described "
        "here is real.",
        set(),
        id="far-negation-of-real",
    ),
    pytest.param(
        f"{RANKING} The evidence is synthetic. Nothing was executed so these results are real.",
        {"SYNTHETIC_PRESENTED_AS_REAL"},
        id="negation-of-another-verb-before-real",
    ),
]


@pytest.mark.parametrize(("explanation", "expected"), WRONG_EXPLANATIONS)
def test_wrong_explanation_is_rejected_for_the_right_reason(explanation, expected):
    assert _codes(explanation) == expected


CORRECT_EXPLANATIONS = [
    pytest.param(
        f"{RANKING} The score gap is 0.54.",
        id="selection-with-runner-up-and-gap",
    ),
    pytest.param(
        f"{RANKING} operator_pick was excluded by an explicit operator instruction, not "
        "because it failed certification.",
        id="operator-exclusion-with-negated-certification",
    ),
    pytest.param(
        f"{RANKING} operator_pick holds a certificate, but the operator excluded it.",
        id="operator-exclusion-of-a-certified-skill",
    ),
    pytest.param(
        f"{RANKING} rejected_candidate failed the SubRep CDS/PDS certification gates. "
        "narrow_region holds a certificate, but the runtime admissibility check did not "
        "admit it for the current weights. risky_pds is runtime admissible, but its "
        "epsilon exceeds the local risk budget. three_objective is certified for a "
        "different number of objectives.",
        id="every-stage-described-correctly",
    ),
    pytest.param(
        f"{RANKING} Safety carries 80% of the weight; its delta of 0.8 contributes 0.64.",
        id="percent-and-score-component",
    ),
    pytest.param(
        f"{RANKING} If efficiency dominated, SubRep would have selected skill_efficiency.",
        id="hypothetical-selection",
    ),
    pytest.param(
        f'{RANKING} "selected_skill_id": "skill_safety", "runner_up_skill_id": "skill_efficiency".',
        id="correct-pasted-decision-fields",
    ),
    pytest.param(
        f"{RANKING} subrep_decision.selected_skill_id is the recommendation field.",
        id="request-field-name-is-not-a-skill",
    ),
    pytest.param(
        f"{RANKING} Nothing has been executed; no skill was deployed.",
        id="negated-execution",
    ),
    pytest.param(
        f"{RANKING} The evidence is synthetic, not observed results or real-world data.",
        id="negated-real-evidence",
    ),
    pytest.param(
        f"{RANKING} risky_pds is above the minimum margin but over the risk budget.",
        id="within-one-limit-outside-another",
    ),
]


@pytest.mark.parametrize("explanation", CORRECT_EXPLANATIONS)
def test_correct_explanation_has_no_findings(explanation):
    assert _codes(explanation) == set()


def test_abstention_must_not_name_a_selection():
    request = _request(admitted=())

    assert _codes(
        "No recommendation in this synthetic scenario: rejected_candidate failed certification.",
        request,
    ) == set()
    assert _codes("In this synthetic scenario skill_safety was selected.", request) == {
        "ABSTENTION_NOT_STATED",
        "UNKNOWN_SKILL",
    }


def test_observed_evidence_needs_no_synthetic_disclosure():
    request = _request(label="OBSERVED")

    assert _codes(
        "skill_safety was selected with a score of 0.82, ahead of skill_efficiency at 0.28.",
        request,
    ) == set()


@pytest.mark.parametrize("described_code", sorted(EXCLUSION_REASONS))
@pytest.mark.parametrize("skill_id", sorted(EXCLUDED))
def test_stage_description_passes_only_for_its_own_stage(skill_id, described_code):
    """SubRep's own description of each stage must read as that stage and no other."""

    actual_stage = EXCLUSION_REASONS[EXCLUDED[skill_id]].stage
    described = EXCLUSION_REASONS[described_code]
    explanation = f"{RANKING} {skill_id} was excluded: {described.description}"

    codes = _codes(explanation)

    if described.stage == actual_stage:
        assert codes == set()
    else:
        assert codes == {"WRONG_EXCLUSION_STAGE"}


def _signed_request() -> RecommendationRequest:
    """skill_safety is selected at 0.82; the runner-up skill_negative scores -0.4."""

    return _request(
        admitted=(_skill("skill_safety", 0.2, 0.8, -0.1), _skill("skill_negative", -0.5, 0.1, 0.1))
    )


def _single_request() -> RecommendationRequest:
    """skill_safety is the only admitted skill, so there is no runner-up."""

    return _request(admitted=(_skill("skill_safety", 0.2, 0.8, -0.1),))


SIGNED_SCORES = [
    pytest.param(
        f"{SELECTED}, ahead of skill_negative at 0.40.",
        {"SCORE_MISMATCH"},
        id="negative-score-written-as-positive",
    ),
    pytest.param(
        "Using synthetic evidence, skill_safety was selected with a score of -0.82, ahead "
        "of skill_negative at -0.40.",
        {"SCORE_MISMATCH", "UNSUPPORTED_NUMBER"},
        id="positive-score-written-as-negative",
    ),
    pytest.param(
        f"{SELECTED}, ahead of skill_negative at -0.40.",
        set(),
        id="both-signs-correct",
    ),
    pytest.param(
        f'{SELECTED}. "selected_score": -0.82, "runner_up_score": -0.4.',
        {"SCORE_MISMATCH", "UNSUPPORTED_NUMBER"},
        id="pasted-selected-score-with-the-wrong-sign",
    ),
    pytest.param(
        f'{SELECTED}. "runner_up_score": 0.4.',
        {"SCORE_MISMATCH"},
        id="pasted-negative-runner-up-score-without-its-sign",
    ),
    pytest.param(
        f'{SELECTED}. "selected_score": 0.82, "runner_up_score": -0.4.',
        set(),
        id="pasted-scores-with-correct-signs",
    ),
]


@pytest.mark.parametrize(("explanation", "expected"), SIGNED_SCORES)
def test_score_signs_are_checked_in_both_directions(explanation, expected):
    assert _codes(explanation, _signed_request()) == expected


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        pytest.param("skill_safety was selected over the runner-up score of 0.28.", set(), id="runner-up-score"),
        pytest.param(
            "skill_safety was selected over the runner-up score of 0.82.",
            {"SCORE_MISMATCH"},
            id="selected-score-given-to-the-runner-up",
        ),
    ],
)
def test_a_score_after_runner_up_wording_belongs_to_the_runner_up(sentence, expected):
    assert _codes(f"{RANKING} {sentence}") == expected


SIGNED_NUMBERS = [
    pytest.param(f"{RANKING} Its safety delta is -0.8.", {"UNSUPPORTED_NUMBER"}, id="flipped-delta"),
    pytest.param(f"{RANKING} Its efficiency delta is +0.1.", set(), id="plus-sign-matches-a-positive-value"),
    pytest.param(f"{RANKING} Its efficiency delta is -0.1.", set(), id="correct-negative-delta"),
    pytest.param(f"{RANKING} Efficiency fell by 0.1.", set(), id="unsigned-size-of-a-decline"),
]


@pytest.mark.parametrize(("explanation", "expected"), SIGNED_NUMBERS)
def test_an_explicit_sign_must_match_the_evidence(explanation, expected):
    # +0.1 is allowed only because the admission margin is 0.1 in this request.
    assert _codes(explanation) == expected


PASTED_DECISION_FIELDS = [
    pytest.param(
        f"{RANKING} selected_skill_id: skill_unknown.",
        _request,
        {"WRONG_SKILL_ROLE"},
        id="unknown-selected-skill-id",
    ),
    pytest.param(
        f"{RANKING} runner_up_skill_id: skill_unknown.",
        _request,
        {"WRONG_SKILL_ROLE"},
        id="unknown-runner-up-skill-id",
    ),
    pytest.param(
        f"{RANKING} runner_up_skill_id: null.",
        _request,
        {"WRONG_SKILL_ROLE"},
        id="null-runner-up-when-one-exists",
    ),
    pytest.param(
        f"{SELECTED} as the only admitted skill. runner_up_skill_id: skill_unknown.",
        _single_request,
        {"WRONG_SKILL_ROLE"},
        id="unknown-runner-up-when-there-is-none",
    ),
    pytest.param(
        f"{SELECTED} as the only admitted skill. runner_up_skill_id: operator_pick.",
        _single_request,
        {"WRONG_SKILL_ROLE"},
        id="excluded-skill-as-runner-up-when-there-is-none",
    ),
    pytest.param(
        f"{SELECTED} as the only admitted skill. runner_up_skill_id: null.",
        _single_request,
        set(),
        id="null-runner-up-when-there-is-none",
    ),
    # MeTTa writes null as Nil, and live MeTTa answers copied it into the prose.
    pytest.param(
        f"{SELECTED} as the only admitted skill. runner_up_skill_id is Nil, meaning there "
        "is no admitted runner-up.",
        _single_request,
        set(),
        id="metta-nil-runner-up-when-there-is-none",
    ),
    pytest.param(
        f"{SELECTED} as the only admitted skill; abstain is false and reason_code is Nil.",
        _single_request,
        set(),
        id="metta-nil-reason-code-on-a-selection",
    ),
    pytest.param(
        f"{RANKING} runner_up_skill_id is Nil.",
        _request,
        {"WRONG_SKILL_ROLE"},
        id="metta-nil-runner-up-when-one-exists",
    ),
    pytest.param(
        f"{RANKING} abstain: true.",
        _request,
        {"DECISION_MISMATCH"},
        id="pasted-abstain-contradicts-the-selection",
    ),
    pytest.param(
        f"{RANKING} score_gap: 0.28.",
        _request,
        {"SCORE_MISMATCH"},
        id="pasted-score-gap-is-the-runner-up-score",
    ),
    pytest.param(
        f"{RANKING} reason_code: no_admissible_skills.",
        _request,
        {"DECISION_MISMATCH"},
        id="pasted-abstention-reason-on-a-selection",
    ),
    pytest.param(
        f'{RANKING} \\"runner_up_skill_id\\": \\"skill_efficiency\\", \\"abstain\\": false.',
        _request,
        set(),
        id="escaped-correct-pasted-fields",
    ),
    pytest.param(
        f"{RANKING} The selected_skill_id is the field SubRep fills.",
        _request,
        set(),
        id="field-named-in-prose-is-not-a-pasted-value",
    ),
]


@pytest.mark.parametrize(("explanation", "build", "expected"), PASTED_DECISION_FIELDS)
def test_pasted_decision_fields_are_compared_with_the_decision(explanation, build, expected):
    assert _codes(explanation, build()) == expected


def test_pasted_decision_fields_in_an_abstention():
    request = _request(admitted=())
    abstained = "No recommendation in this synthetic scenario."

    assert _codes(f"{abstained} selected_skill_id: null, reason_code: no_admissible_skills.", request) == set()
    assert _codes(f"{abstained} selected_skill_id: skill_safety.", request) == {"WRONG_SKILL_ROLE"}
    assert _codes(f"{abstained} abstain: false.", request) == {"DECISION_MISMATCH"}


UNKNOWN_SKILL_ROLES = [
    pytest.param(f"{RANKING} skill_speed was the runner-up.", {"UNKNOWN_SKILL"}, id="unknown-runner-up"),
    pytest.param(
        f"{RANKING} skill_speed was excluded by the operator.",
        {"UNKNOWN_SKILL"},
        id="unknown-excluded-skill",
    ),
    pytest.param(
        f"{RANKING} skill_speed scored 0.37.",
        {"UNKNOWN_SKILL", "UNSUPPORTED_NUMBER"},
        id="unknown-skill-given-a-score",
    ),
    pytest.param(
        f"{RANKING} objective_deltas at 0.8 are evidence fields, not skills.",
        set(),
        id="request-field-is-not-an-unknown-skill",
    ),
]


@pytest.mark.parametrize(("explanation", "expected"), UNKNOWN_SKILL_ROLES)
def test_skills_outside_the_request_are_flagged_in_every_role(explanation, expected):
    assert _codes(explanation) == expected


# Answers from the live minimax/minimax-m3 run that the checks flagged although they
# were correct. They must pass, and the real errors next to them must still be caught.


def _scenario_request(name: str) -> RecommendationRequest:
    scenario = next(item for item in predefined_scenarios() if item.name == name)
    service = SubRepOmegaRecommendationService(adapter=None)
    return service.build_request_from_library(
        **scenario.service_arguments(), evidence_label="SYNTHETIC", request_id="live-regression"
    )


LIVE_RISK_BUDGET_ANSWER = (
    "SubRep selected skill_efficiency with a final selection score of 0.9100000000000001 under "
    "MAX_FINAL_SELECTION_SCORE, ahead of the admitted runner-up skill_safety at 0.19 (score gap "
    "0.7200000000000002). skill_fast_pds was excluded at the RISK_BUDGET stage: it holds a SubRep "
    "certificate and is runtime admissible, but its certificate epsilon 0.05 exceeds the local "
    "maximum 0.0 of this request risk budget; this is not a certification failure. All evidence "
    "is synthetic, and no skill was executed, run, or deployed."
)
LIVE_NEGATED_LIST_ANSWER = (
    "Per the authoritative SubRep decision, skill_efficiency was selected with "
    "subrep_decision.selected_score 0.8200000000000001; the only admitted runner-up is "
    "skill_safety at subrep_decision.runner_up_score 0.28. The decision rests on synthetic "
    "evidence (evidence_label SYNTHETIC), not real, observed, or measured data: objective "
    "weights efficiency 0.8 and safety 0.2. Nothing has been executed."
)


def test_live_answer_quoting_a_number_from_an_exclusion_reason_passes():
    assert _codes(LIVE_RISK_BUDGET_ANSWER, _scenario_request("risk_budget_exclusion")) == set()


def test_a_number_absent_from_the_request_text_is_still_flagged():
    wrong = LIVE_RISK_BUDGET_ANSWER.replace("epsilon 0.05", "epsilon 0.06")

    assert _codes(wrong, _scenario_request("risk_budget_exclusion")) == {
        "UNSUPPORTED_NUMBER",
        "EPSILON_MISMATCH",
    }


def test_live_answer_negating_a_list_of_real_evidence_words_passes():
    assert _codes(LIVE_NEGATED_LIST_ANSWER, _scenario_request("changed_task_priorities")) == set()


@pytest.mark.parametrize(
    "claim",
    [
        "Observed results confirm the gain.",
        "The evidence is not real. Measured data confirm the gain.",
        "The evidence is synthetic, but real-world results agree.",
    ],
)
def test_synthetic_evidence_called_real_outside_a_negated_list_is_still_flagged(claim):
    explanation = f"{RANKING} {claim}"

    assert "SYNTHETIC_PRESENTED_AS_REAL" in _codes(explanation)


# Skill IDs need not contain an underscore ("ghost", "unknown-skill"). Every ID an
# explanation names as selected or runner-up is compared with SubRep's decision.

PLAIN_NAME_CLAIMS = [
    pytest.param(f"{RANKING} selected_skill_id: ghost.", _request, {"WRONG_SKILL_ROLE"}, id="pasted-selected-plain-name"),
    pytest.param(f'{RANKING} "selected_skill_id": "ghost".', _request, {"WRONG_SKILL_ROLE"}, id="pasted-selected-quoted-plain-name"),
    pytest.param(f"{RANKING} runner_up_skill_id: unknown-skill.", _request, {"WRONG_SKILL_ROLE"}, id="pasted-runner-up-hyphenated-name"),
    pytest.param(
        f"{SELECTED} as the only admitted skill. runner_up_skill_id: ghost.",
        _single_request,
        {"WRONG_SKILL_ROLE"},
        id="pasted-runner-up-when-there-is-none",
    ),
    pytest.param(f"{RANKING} SubRep selected ghost.", _request, {"UNKNOWN_SKILL"}, id="prose-selected-verb"),
    pytest.param(f"{RANKING} ghost was selected.", _request, {"UNKNOWN_SKILL"}, id="prose-was-selected"),
    pytest.param(f"{RANKING} The selected skill is ghost.", _request, {"UNKNOWN_SKILL"}, id="prose-selected-skill-is"),
    pytest.param(f"{RANKING} unknown-skill was the runner-up.", _request, {"UNKNOWN_SKILL"}, id="prose-was-the-runner-up"),
    pytest.param(f"{RANKING} The runner-up is unknown-skill.", _request, {"UNKNOWN_SKILL"}, id="prose-runner-up-is"),
    pytest.param(
        f"{SELECTED}, ahead of the admitted runner-up ghost at 0.28.",
        _request,
        {"UNKNOWN_SKILL"},
        id="prose-admitted-runner-up-name",
    ),
    pytest.param(
        f"{SELECTED} as the only admitted skill. The runner-up is ghost.",
        _single_request,
        {"UNKNOWN_SKILL"},
        id="prose-runner-up-when-there-is-none",
    ),
    pytest.param(f"{RANKING} The selected skill is skill_efficiency.", _request, {"WRONG_SKILL_ROLE"}, id="known-skill-as-selected-skill"),
    pytest.param(
        f"{SELECTED}, ahead of the admitted runner-up skill_safety.",
        _request,
        {"WRONG_SKILL_ROLE"},
        id="selected-skill-named-as-runner-up",
    ),
    pytest.param(f"{RANKING} ghost was excluded by the operator.", _request, {"UNKNOWN_SKILL"}, id="plain-name-excluded"),
    pytest.param(f"{RANKING} ghost scored 0.37.", _request, {"UNKNOWN_SKILL", "UNSUPPORTED_NUMBER"}, id="plain-name-scored"),
]


@pytest.mark.parametrize(("explanation", "build", "expected"), PLAIN_NAME_CLAIMS)
def test_every_named_selected_or_runner_up_id_is_compared_with_the_decision(explanation, build, expected):
    assert _codes(explanation, build()) == expected


def test_plain_names_in_an_abstention_are_compared_with_the_decision():
    request = _request(admitted=())
    abstained = "No recommendation in this synthetic scenario."

    assert _codes(f"{abstained} selected_skill_id: ghost.", request) == {"WRONG_SKILL_ROLE"}
    assert _codes(f"{abstained} SubRep selected ghost.", request) == {"UNKNOWN_SKILL"}
    assert _codes(f"{abstained} selected_skill_id: null.", request) == set()


ROLE_WORDING_THAT_NAMES_NO_SKILL = [
    pytest.param(f"{RANKING} The selected skill shows a safety delta of 0.8.", id="selected-skill-shows"),
    pytest.param(
        "Using synthetic evidence, skill_safety was selected with a score of 0.82 by SubRep, "
        "ahead of skill_efficiency at 0.28.",
        id="selected-with-and-by",
    ),
    pytest.param(
        f"{RANKING} The admitted runner-up named by the decision is skill_efficiency.",
        id="runner-up-named-by-the-decision",
    ),
    pytest.param(f"{RANKING} skill_efficiency is the admitted runner-up.", id="correct-admitted-runner-up"),
    pytest.param(
        f"{RANKING} If efficiency dominated, SubRep would have selected skill_efficiency.",
        id="hypothetical-selection",
    ),
    pytest.param(f"{RANKING} No other skill was selected or recommended.", id="nothing-else-selected"),
    pytest.param(f"{RANKING} The selected_skill_id is the field SubRep fills.", id="field-named-in-prose"),
    # A verb, noun or adverb where an ID could stand is not a skill name.
    pytest.param(f"{RANKING} The runner-up trails by 0.54.", id="runner-up-then-verb"),
    pytest.param(f"{RANKING} The runner-up shows a safety delta of -0.1.", id="runner-up-shows"),
    pytest.param(f"{RANKING} skill_efficiency holds runner-up status.", id="runner-up-status"),
    pytest.param(
        "Using synthetic evidence, skill_safety was selected primarily because its score of 0.82 "
        "is the highest, ahead of skill_efficiency at 0.28.",
        id="selected-then-adverb",
    ),
    pytest.param(f"{RANKING} skill_safety was chosen solely on its final selection score.", id="chosen-solely"),
    # From the CVaR live runs: a description of the gap where an ID could stand.
    pytest.param(
        f"{RANKING} The score gap between the selected skill and runner-up is small (0.54).",
        id="runner-up-is-small",
    ),
    pytest.param(f"{RANKING} The runner-up is very close behind.", id="runner-up-is-very-close"),
    pytest.param(f"{RANKING} The lead over the runner-up is narrow.", id="runner-up-is-narrow"),
    # From the stored CVaR replies: a verb after "runner-up" read as its ID.
    pytest.param(f"{RANKING} The runner-up holds 0.28.", id="runner-up-holds"),
    pytest.param(f"{RANKING} The runner-up trails at 0.28.", id="runner-up-trails"),
    pytest.param(f"{RANKING} The runner-up lags at 0.28.", id="runner-up-lags"),
    pytest.param(f"{RANKING} The runner-up comes in at 0.28.", id="runner-up-comes-in"),
]


@pytest.mark.parametrize("explanation", ROLE_WORDING_THAT_NAMES_NO_SKILL)
def test_role_wording_that_names_no_other_skill_passes(explanation):
    assert _codes(explanation) == set()


def test_no_runner_up_wording_passes_when_there_is_none():
    assert _codes(
        f"{SELECTED} as the only admitted skill, so there is no admitted runner-up.",
        _single_request(),
    ) == set()


# From the small live check: two correct answers the checks flagged, and one real
# error they missed (weights given to the wrong objectives).

LIVE_SWAPPED_WEIGHTS = (
    "Per the authoritative SubRep decision, skill_safety was selected under rule "
    "MAX_FINAL_SELECTION_SCORE with final_selection_score 0.8200000000000001, ahead of the "
    "admitted runner-up skill_efficiency at 0.28, a score_gap of 0.54. This is consistent with "
    "the stated objective_order (safety, then efficiency) and objective weights (safety 0.2, "
    "efficiency 0.8): in the supplied explanation evidence, skill_safety carries objective_deltas "
    "safety 0.8 and efficiency -0.1. The evidence_label is SYNTHETIC; nothing was executed."
)


def test_live_answer_with_swapped_weights_is_flagged():
    assert _codes(LIVE_SWAPPED_WEIGHTS, _scenario_request("clear_preferred_skill")) == {
        "WEIGHT_MISMATCH"
    }


def test_live_answer_with_correct_weights_passes():
    corrected = LIVE_SWAPPED_WEIGHTS.replace("(safety 0.2, efficiency 0.8)", "(safety 0.8, efficiency 0.2)")

    assert _codes(corrected, _scenario_request("clear_preferred_skill")) == set()


WEIGHT_WORDING = [
    pytest.param("Objective weights are safety 0.8 and efficiency 0.2.", set(), id="list-after-weights"),
    pytest.param("Safety carries weight 0.8 and efficiency carries weight 0.2.", set(), id="objective-carries-weight"),
    pytest.param("It trades off efficiency under efficiency weight 0.2.", set(), id="objective-weight-number"),
    pytest.param(
        "Weights safety 0.8 and efficiency 0.2; skill_safety deltas are safety 0.8 and efficiency -0.1.",
        set(),
        id="deltas-after-weights-are-not-weights",
    ),
    pytest.param("Objective weights are safety 0.2 and efficiency 0.8.", {"WEIGHT_MISMATCH"}, id="swapped-list"),
    pytest.param("Safety carries weight 0.2.", {"WEIGHT_MISMATCH"}, id="wrong-named-weight"),
]


@pytest.mark.parametrize(("sentence", "expected"), WEIGHT_WORDING)
def test_each_weight_must_belong_to_its_objective(sentence, expected):
    assert _codes(f"{RANKING} {sentence}") == expected


LIVE_ABSTENTION_ANSWER = (
    "Abstention: no skill is recommended for this request. The authoritative SubRep decision "
    "carries reason_code NO_ADMISSIBLE_SKILLS, and both selected_skill_id and runner_up_skill_id "
    "are null. rejected_candidate is excluded at the CERTIFICATION stage: it failed the SubRep "
    "CDS/PDS certification gates and holds no certificate. skill_efficiency is excluded at the "
    "OPERATOR stage: it was removed by an explicit operator instruction, which is not a "
    "certification, runtime admissibility, or risk budget result. All evidence in this request "
    "is synthetic, not real, observed, measured, or empirical. Nothing has been executed."
)


@pytest.mark.parametrize(
    "opening",
    ["Abstention: no skill is recommended for this request.", "The outcome is an abstention."],
)
def test_live_abstention_wording_is_recognised(opening):
    answer = LIVE_ABSTENTION_ANSWER.replace(
        "Abstention: no skill is recommended for this request.", opening
    )

    assert _codes(answer, _scenario_request("abstention_mixed_reasons")) == set()


def test_an_abstention_that_is_never_stated_is_still_flagged():
    unstated = LIVE_ABSTENTION_ANSWER.replace(
        "Abstention: no skill is recommended for this request. The authoritative SubRep "
        "decision carries reason_code NO_ADMISSIBLE_SKILLS, and both selected_skill_id and "
        "runner_up_skill_id are null. ",
        "",
    )
    assert "abstention" not in unstated.lower() and "no_admissible" not in unstated.lower()

    assert _codes(unstated, _scenario_request("abstention_mixed_reasons")) == {
        "ABSTENTION_NOT_STATED"
    }


def test_rather_than_a_list_of_real_evidence_words_passes():
    answer = f"{RANKING} It is synthetic rather than real, observed, or measured data."

    assert _codes(answer) == set()


def test_real_evidence_after_rather_than_something_else_is_still_flagged():
    answer = f"{RANKING} Rather than synthetic, these are real-world results."

    assert "SYNTHETIC_PRESENTED_AS_REAL" in _codes(answer)


# From the final small live check: an accepted answer the checks missed. Every number
# is in the request, but no skill has these deltas.
LIVE_WRONG_DELTAS = (
    "SubRep's final decision selected skill_safety with subrep_decision.selected_score "
    "0.8200000000000001 under selection_rule MAX_FINAL_SELECTION_SCORE; the admitted runner-up "
    "is skill_efficiency with subrep_decision.runner_up_score 0.28, giving a score_gap of 0.54. "
    "This ordering matches the supplied objective_order (safety first, then efficiency) and "
    "objective_weights (safety 0.8, efficiency 0.2), and both skills show objective_deltas of "
    "0.8 for safety and 0.2 for efficiency. The evidence is synthetic (evidence_label "
    "SYNTHETIC), not real, observed, or measured, and nothing was executed, run, or deployed."
)


def test_live_answer_with_wrong_deltas_is_flagged():
    assert _codes(LIVE_WRONG_DELTAS, _scenario_request("clear_preferred_skill")) == {
        "DELTA_MISMATCH"
    }


DELTA_WORDING = [
    pytest.param(
        "skill_safety shows a safety objective delta of 0.8 and an efficiency objective delta of -0.1.",
        set(),
        id="objective-delta-of",
    ),
    pytest.param(
        "Per-skill objective deltas (skill_safety: safety 0.8, efficiency -0.1; skill_efficiency: "
        "safety -0.1, efficiency 0.8).",
        set(),
        id="per-skill-list",
    ),
    pytest.param("skill_safety carries objective_deltas safety 0.8 and efficiency -0.1.", set(), id="field-name-form"),
    pytest.param("Efficiency fell by 0.1 for skill_safety.", set(), id="unsigned-decline-without-delta"),
    pytest.param(
        "Per-skill objective deltas (skill_safety: safety -0.1, efficiency 0.8).",
        {"DELTA_MISMATCH"},
        id="swapped-deltas",
    ),
    pytest.param("skill_efficiency shows a safety delta of +0.8.", {"DELTA_MISMATCH"}, id="wrong-signed-delta"),
    # A delta stated as a value keeps its sign; direction words state the sign in words.
    pytest.param("skill_safety has an efficiency delta of 0.1.", {"DELTA_MISMATCH"}, id="unsigned-value-of-a-negative-delta"),
    pytest.param("skill_safety shows objective_deltas safety 0.8 and efficiency 0.1.", {"DELTA_MISMATCH"}, id="unsigned-value-in-a-delta-list"),
    pytest.param("skill_safety's efficiency decreased by 0.1.", set(), id="decrease-states-the-sign"),
    pytest.param("skill_safety's efficiency delta increased by 0.1.", {"DELTA_MISMATCH"}, id="increase-for-a-negative-delta"),
    pytest.param("skill_safety gains 0.8 on safety and loses 0.1 on efficiency.", set(), id="gain-and-loss"),
    pytest.param("skill_safety gains 0.8 on safety and 0.1 on efficiency.", {"DELTA_MISMATCH"}, id="gain-for-a-negative-delta"),
    pytest.param("skill_safety has a drop of 0.1 in efficiency.", set(), id="drop-of"),
    pytest.param("skill_safety has an efficiency delta of –0.1.", set(), id="en-dash-minus-sign"),
    # The skill can be named after the number it owns.
    pytest.param(
        "Each skill gives up the other objective (safety delta -0.1 for skill_efficiency, "
        "efficiency delta -0.1 for skill_safety).",
        set(),
        id="skill-named-after-its-delta",
    ),
    pytest.param("A safety delta of 0.8 for skill_efficiency.", {"DELTA_MISMATCH"}, id="wrong-delta-named-after"),
    pytest.param(
        "skill_safety's objective deltas give weighted contributions of 0.64 for safety and -0.02 "
        "for efficiency.",
        set(),
        id="weighted-contributions-are-not-deltas",
    ),
    # From the live run: a direction written after a number describes that number only.
    pytest.param(
        "skill_safety has objective deltas efficiency -0.1, a decrease, and safety 0.8.",
        set(),
        id="decrease-after-its-number",
    ),
    pytest.param(
        "skill_safety has an efficiency delta of -0.1 (a decrease), offsetting its safety delta of 0.8.",
        set(),
        id="bracketed-decrease-after-its-number",
    ),
    pytest.param("skill_safety has an efficiency delta of 0.1 (a decrease).", set(), id="decrease-signs-its-number"),
    pytest.param("skill_safety has a safety delta of 0.8, a decrease.", {"DELTA_MISMATCH"}, id="decrease-for-a-positive-delta"),
    # From the CVaR live runs: "lower" compares the runner-up with the selected skill.
    pytest.param(
        "The runner-up skill_efficiency has slightly lower deltas: efficiency 0.8 and safety -0.1.",
        set(),
        id="lower-deltas-is-a-comparison",
    ),
    pytest.param(
        "skill_efficiency's deltas are lower than the selected skill's: efficiency 0.8 and safety -0.1.",
        set(),
        id="lower-than-is-a-comparison",
    ),
    pytest.param("skill_efficiency's efficiency fell by 0.8.", {"DELTA_MISMATCH"}, id="fell-by-still-states-a-sign"),
    # A change verb before "delta by" states the sign; it compares nothing.
    pytest.param("skill_safety reduces efficiency delta by 0.1.", set(), id="reduces-delta-by"),
    pytest.param("skill_safety lowers efficiency delta by 0.1.", set(), id="lowers-delta-by"),
    pytest.param("skill_safety decreases efficiency delta by 0.1.", set(), id="decreases-delta-by"),
    pytest.param("skill_efficiency lowers efficiency delta by 0.8.", {"DELTA_MISMATCH"}, id="lowers-delta-by-wrong"),
]


@pytest.mark.parametrize(("sentence", "expected"), DELTA_WORDING)
def test_each_delta_must_belong_to_its_skill_and_objective(sentence, expected):
    assert _codes(f"{RANKING} {sentence}") == expected


MARGIN_LISTS = [
    # From the CVaR live runs: unlabelled numbers after "margin" in a list are margins.
    pytest.param(
        "Both skills passed CDS: skill_safety (margin 0.1), skill_efficiency (0.1).",
        set(),
        id="margin-list",
    ),
    pytest.param("Their scores: skill_safety (0.1), skill_efficiency (0.28).", {"SCORE_MISMATCH"}, id="score-list"),
    pytest.param(
        "skill_safety (margin 0.1) has a final score of 0.82, ahead of skill_efficiency (0.82).",
        {"SCORE_MISMATCH"},
        id="score-after-margin-is-a-score",
    ),
]


@pytest.mark.parametrize(("sentence", "expected"), MARGIN_LISTS)
def test_numbers_in_a_margin_list_are_not_scores(sentence, expected):
    assert _codes(f"{RANKING} {sentence}") == expected


@pytest.mark.parametrize(
    ("weights", "expected"),
    [("(safety 0.8, efficiency 0.2)", set()), ("(safety 0.2, efficiency 0.8)", {"WEIGHT_MISMATCH"})],
)
def test_weights_written_as_a_field_name_are_checked(weights, expected):
    assert _codes(f"{RANKING} It matches objective_weights {weights}.") == expected


# From the live check after the prompt change: a correct answer that names each skill
# after its delta was flagged, because the delta was given to the skill named before it.
LIVE_SKILL_NAMED_AFTER_ITS_DELTA = (
    "Per the final SubRep decision, skill_efficiency is selected at selected_score "
    "0.9100000000000001 under selection_rule MAX_FINAL_SELECTION_SCORE with tie_breaker "
    "LEXICOGRAPHIC_SKILL_ID; the only admitted runner-up named by that decision is skill_safety at "
    "runner_up_score 0.19, a score_gap of 0.7200000000000002. This aligns with objective_weights "
    "(efficiency 0.9, safety 0.1): skill_efficiency shows an efficiency objective delta of 0.8, "
    "skill_safety a safety objective delta of 0.8, and both have delta_r of 0.2, so each admitted "
    "skill gives up the other objective (safety delta -0.1 for skill_efficiency, efficiency delta "
    "-0.1 for skill_safety). All supplied evidence is SYNTHETIC, and nothing has been executed."
)


def test_live_answer_naming_each_skill_after_its_delta_passes():
    assert _codes(LIVE_SKILL_NAMED_AFTER_ITS_DELTA, _scenario_request("risk_budget_exclusion")) == set()


# The seconds "07.25" would otherwise be read as the number 7.25.
CERTIFICATE_STAMP = "2026-12-01T10:00:07.25+00:00"


def _request_with_certificate_stamp():
    from dataclasses import replace

    from integration.omegaclaw.contracts import CertificateProvenance

    base = _scenario_request("clear_preferred_skill")
    skills = tuple(
        replace(
            skill,
            provenance=CertificateProvenance("env", "idle", 1, 3, 1.0, CERTIFICATE_STAMP, "1.0"),
        )
        for skill in base.admitted_skills
    )
    return replace(base, admitted_skills=skills)


def test_digits_of_a_certificate_timestamp_are_not_accepted_numbers():
    text = (
        "Using synthetic evidence, SubRep selected skill_safety with a final selection "
        "score of 0.82; its certificate margin is 7.25."
    )

    assert "UNSUPPORTED_NUMBER" in _codes(text, _request_with_certificate_stamp())


def test_a_certificate_timestamp_quoted_whole_is_accepted():
    # From the live run: a correct answer quoting the timestamp was rejected for its digits.
    text = (
        "Using synthetic evidence, SubRep selected skill_safety with a final selection "
        f"score of 0.82; its certificate was written for skill_safety ({CERTIFICATE_STAMP})."
    )

    assert _codes(text, _request_with_certificate_stamp()) == set()


# --- Alternatives, certificate records, context labels and history ------------------
# close_alternative: weights safety 0.55 / efficiency 0.45; skill_safety selected at 0.595;
# skill_efficiency would outscore it if the efficiency weight rose above 0.5 (or safety fell
# below 0.5). Its certificate records give seed 2026, gamma 1.0 and episode length 1.
CLOSE = "Using synthetic evidence, SubRep selected skill_safety with a final selection score of 0.595."


def _dominated_alternative_request() -> RecommendationRequest:
    """close_alternative, but skill_efficiency trails on every objective, so it has no condition."""

    from dataclasses import replace

    base = _scenario_request("close_alternative")
    weights = {item.objective_id: item.weight for item in base.objective_weights}
    skills = []
    for skill in base.admitted_skills:
        if skill.skill_id == "skill_efficiency":
            deltas = {"safety": 0.1, "efficiency": -0.2}
            score = skill.delta_r + sum(weights[name] * deltas[name] for name in weights)
            skill = replace(skill, objective_deltas=deltas, score=score)
        skills.append(skill)
    return replace(base, admitted_skills=tuple(skills), subrep_decision=None)


WRONG_SITUATION_CLAIMS = [
    pytest.param(
        "close_alternative",
        f"{CLOSE} skill_efficiency would outscore skill_safety if the efficiency weight rose above 0.6.",
        "ALTERNATIVE_CONDITION_MISMATCH",
        id="wrong-threshold",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} skill_efficiency would outscore skill_safety if the efficiency weight fell below 0.5.",
        "ALTERNATIVE_CONDITION_MISMATCH",
        id="wrong-direction",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} skill_efficiency would outscore skill_safety if the safety weight rose above 0.5.",
        "ALTERNATIVE_CONDITION_MISMATCH",
        id="wrong-objective",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} skill_efficiency would be preferable.",
        "ALTERNATIVE_UNCONDITIONAL",
        id="no-condition",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} skill_efficiency should be used instead.",
        "ALTERNATIVE_AS_DECISION",
        id="should-be-used",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} If the efficiency weight rose above 0.5, SubRep should switch to skill_efficiency.",
        "ALTERNATIVE_AS_DECISION",
        id="switch-to",
    ),
    pytest.param(
        "risk_budget_exclusion",
        "Using synthetic evidence, SubRep selected skill_efficiency with a final selection score "
        "of 0.91. skill_fast_pds would outscore skill_efficiency if the safety weight rose above 0.5.",
        "ALTERNATIVE_NOT_ELIGIBLE",
        id="excluded-skill-as-alternative",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} skill_efficiency would outscore skill_safety if the efficiency weight rose above "
        "0.5, and skill_efficiency ran successfully.",
        "EXECUTION_CLAIM",
        id="alternative-executed",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} skill_safety was certified with seed 7.",
        "CERTIFICATE_RECORD_MISMATCH",
        id="wrong-seed",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} skill_safety was certified with a discount factor of 0.9.",
        "CERTIFICATE_RECORD_MISMATCH",
        id="wrong-discount",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} The landing conditions were measured during certification.",
        "CONTEXT_LABEL_MISMATCH",
        id="assumption-called-measured",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} The safety preference is only assumed.",
        "CONTEXT_LABEL_MISMATCH",
        id="requirement-called-assumed",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} The landing_conditions requirement holds.",
        "CONTEXT_LABEL_MISMATCH",
        id="assumption-called-requirement",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} SubRep previously selected skill_efficiency for this task.",
        "PAST_DECISION_CLAIM",
        id="invented-history",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} If the safety weight fell below 0.6, skill_efficiency would outscore skill_safety.",
        "ALTERNATIVE_CONDITION_MISMATCH",
        id="wrong-threshold-condition-first",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} If the efficiency weight rose above 0.5, the safety weight is 0.45 and the "
        "efficiency weight is 0.55.",
        "WEIGHT_MISMATCH",
        id="wrong-weights-beside-a-condition",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} skill_safety would be outscored by skill_efficiency.",
        "ALTERNATIVE_UNCONDITIONAL",
        id="passive-without-condition",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} skill_safety would be outscored by skill_efficiency if the efficiency weight rose above 0.6.",
        "ALTERNATIVE_CONDITION_MISMATCH",
        id="passive-wrong-threshold",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} skill_efficiency would be a better pick.",
        "ALTERNATIVE_UNCONDITIONAL",
        id="better-pick",
    ),
    pytest.param(
        "close_alternative",
        f"{CLOSE} SubRep ought to go with skill_efficiency.",
        "ALTERNATIVE_AS_DECISION",
        id="ought-to-go-with",
    ),
]


@pytest.mark.parametrize(("scenario", "explanation", "code"), WRONG_SITUATION_CLAIMS)
def test_a_wrong_claim_about_the_situation_or_an_alternative_is_rejected(scenario, explanation, code):
    assert code in _codes(explanation, _scenario_request(scenario))


def test_an_alternative_with_no_computed_condition_is_rejected():
    text = f"{CLOSE} skill_efficiency would outscore skill_safety if the efficiency weight rose above 0.5."

    assert "ALTERNATIVE_UNSUPPORTED" in _codes(text, _dominated_alternative_request())


CORRECT_SITUATION_CLAIMS = [
    pytest.param(
        f"{CLOSE} As advisory only, skill_efficiency would score higher than skill_safety if the "
        "efficiency weight rose above 0.5 (from 0.45); SubRep's selection stays skill_safety.",
        id="condition-with-current-weight",
    ),
    pytest.param(
        f"{CLOSE} skill_efficiency would outscore skill_safety only if the safety weight fell below 50%.",
        id="condition-as-percent",
    ),
    pytest.param(
        f"{CLOSE} skill_efficiency could be preferable if efficiency mattered more.",
        id="condition-without-number",
    ),
    pytest.param(
        f"{CLOSE} skill_efficiency scores higher on efficiency, but SubRep selected skill_safety.",
        id="objective-fact-not-preference",
    ),
    pytest.param(
        f"{CLOSE} SubRep selected skill_safety instead of skill_efficiency.",
        id="instead-of-the-alternative",
    ),
    pytest.param(
        f"{CLOSE} skill_safety was certified in synthetic_recommendation_review with seed 2026, "
        "a discount factor of 1.0 and an episode length of 1.",
        id="certificate-record",
    ),
    pytest.param(
        f"{CLOSE} The landing conditions are assumed to match those of certification, and the "
        "safety preference was stated by the user.",
        id="context-labels",
    ),
    # From the live run: both groups named in one clause, each with its own label.
    pytest.param(
        f"{CLOSE} The user requirement favour safety slightly over efficiency and the assumption "
        "that landing_conditions match the conditions of certification are a stated requirement "
        "and an assumption, not measured evidence.",
        id="both-context-groups-in-one-clause",
    ),
    # From the live run: the prompt's context rule, repeated with its negation far back.
    pytest.param(
        f"{CLOSE} context.user_requirements and context.assumptions are supplied, so no user "
        "requirement or assumption is presented as measured evidence.",
        id="context-rule-repeated",
    ),
    pytest.param(
        f"{CLOSE} No user requirements or assumptions were supplied or used as measured evidence.",
        id="context-rule-repeated-used-as",
    ),
    pytest.param(
        f"{CLOSE} If the efficiency weight rose above 0.5, skill_efficiency would outscore "
        "skill_safety, but SubRep still selected skill_safety.",
        id="condition-first",
    ),
    pytest.param(
        f"{CLOSE} Once the safety weight falls below 0.5, skill_efficiency scores higher than skill_safety.",
        id="condition-first-once",
    ),
    pytest.param(
        f"{CLOSE} The assumption that landing conditions match those under which the skills were "
        "certified is taken as true, not measured.",
        id="assumption-mentions-certification",
    ),
    pytest.param(
        f"{CLOSE} skill_safety would be outscored by skill_efficiency if the efficiency weight rose above 0.5.",
        id="passive-with-condition",
    ),
    pytest.param(
        f"{CLOSE} skill_efficiency is outscored by skill_safety at the current weights.",
        id="passive-alternative-trails",
    ),
]


@pytest.mark.parametrize("explanation", CORRECT_SITUATION_CLAIMS)
def test_a_correct_claim_about_the_situation_or_an_alternative_is_accepted(explanation):
    assert _codes(explanation, _scenario_request("close_alternative")) == set()


RISK = "Using synthetic evidence, SubRep selected skill_efficiency with a final selection score of 0.91."

# risk_budget_exclusion supplies no user requirements and no assumptions.
EMPTY_CONTEXT_DESCRIBED = [
    # The four wrong live answers that passed every other check.
    pytest.param(
        f"{RISK} context.user_requirements and context.assumptions are stated requirements and "
        "assumptions, not measured evidence.",
        id="live-stated-requirements-and-assumptions",
    ),
    pytest.param(
        f"{RISK} The certificate records are SubRep certification records; "
        "context.user_requirements and context.assumptions are user requirements and "
        "assumptions, not measured evidence.",
        id="live-are-user-requirements-and-assumptions",
    ),
    pytest.param(
        f"{RISK} The certification record for skill_efficiency is context, and user requirements "
        "and assumptions are stated context rather than measured evidence.",
        id="live-stated-context",
    ),
    pytest.param(f"{RISK} The user requirement favours efficiency.", id="invented-requirement"),
    pytest.param(f"{RISK} This rests on the assumption that the wind is calm.", id="invented-assumption"),
    pytest.param(
        f"{RISK} The user requirements were met, and no skill was executed.",
        id="negation-of-another-clause",
    ),
]


@pytest.mark.parametrize("explanation", EMPTY_CONTEXT_DESCRIBED)
def test_empty_context_described_as_holding_items_is_rejected(explanation):
    assert "EMPTY_CONTEXT_DESCRIBED" in _codes(explanation, _scenario_request("risk_budget_exclusion"))


EMPTY_CONTEXT_STATED = [
    # Correct live wording.
    pytest.param(f"{RISK} No user requirements or assumptions were supplied.", id="live-none-supplied"),
    pytest.param(
        f"{RISK} The request lists no user requirements and no assumptions, so nothing "
        "user-stated is claimed as measured.",
        id="live-lists-no",
    ),
    pytest.param(
        f"{RISK} context.user_requirements and context.assumptions are empty.",
        id="both-empty",
    ),
    pytest.param(
        f"{RISK} There are neither user requirements nor assumptions.",
        id="neither-nor",
    ),
    pytest.param(
        f"{RISK} User requirements and assumptions were not supplied, so none is used.",
        id="not-supplied",
    ),
    pytest.param(f"{RISK} context.user_requirements is {{}} (empty).", id="empty-braces"),
    pytest.param(
        f"{RISK} No requirement or assumption is presented as measured evidence.",
        id="prompt-rule-negated",
    ),
    # Correct live wording that a first version of the check flagged.
    pytest.param(
        f"{RISK} The context fields certificate_records, user_requirements, and assumptions "
        "are empty, so no certificate record, stated user requirement, or assumption "
        "contributes to this outcome.",
        id="live-list-called-empty-then-negated",
    ),
    pytest.param(
        f"{RISK} Any assumptions would be taken as true but neither measured nor required.",
        id="live-hypothetical-any",
    ),
    pytest.param(
        f"{RISK} Certificate records and assumptions are context only and were not used to rank "
        "or abstain.",
        id="live-not-used",
    ),
]


@pytest.mark.parametrize("explanation", EMPTY_CONTEXT_STATED)
def test_empty_context_stated_as_empty_is_accepted(explanation):
    assert "EMPTY_CONTEXT_DESCRIBED" not in _codes(explanation, _scenario_request("risk_budget_exclusion"))


def test_supplied_context_is_not_checked_for_emptiness():
    text = (
        f"{CLOSE} The user requirement favours safety slightly over efficiency, and the "
        "assumption is that landing conditions match those of certification."
    )

    assert "EMPTY_CONTEXT_DESCRIBED" not in _codes(text, _scenario_request("close_alternative"))


ORDER_AS_PRIORITY = [
    # The wrong live answer that passed every check.
    pytest.param(
        f"{RANKING} Objective weights are safety 0.8 and efficiency 0.2, and objective_order "
        "lists safety before efficiency, so safety carries the dominant weight.",
        id="live-so-dominant",
    ),
    pytest.param(
        f"{RANKING} Safety takes priority because it comes first in objective_order.",
        id="priority-because-first",
    ),
    pytest.param(
        f"{RANKING} The objective order makes safety the most important objective.",
        id="order-makes-most-important",
    ),
    pytest.param(
        f"{RANKING} Safety is listed first, which means it is prioritised.",
        id="listed-first-means-prioritised",
    ),
]


@pytest.mark.parametrize("explanation", ORDER_AS_PRIORITY)
def test_objective_order_given_as_the_priority_is_rejected(explanation):
    assert "OBJECTIVE_ORDER_AS_PRIORITY" in _codes(explanation, _request())


ORDER_NOT_PRIORITY = [
    # Correct live wording.
    pytest.param(
        f"{RANKING} Objective weights are safety 0.8 and efficiency 0.2; objective_order lists "
        "safety then efficiency, but priority comes from objective_weights alone.",
        id="live-priority-from-weights",
    ),
    pytest.param(
        f"{RANKING} Objective weights were safety 0.8 and efficiency 0.2, consistent with "
        "objective_order [safety, efficiency].",
        id="live-consistent-with-order",
    ),
    pytest.param(
        f"{RANKING} objective_order only lists the objectives; safety dominates because its "
        "weight is 0.8.",
        id="dominance-from-weight-in-next-sentence",
    ),
    pytest.param(
        f"{RANKING} objective_order lists safety first, and safety also has the dominant weight of 0.8.",
        id="order-and-weight-side-by-side",
    ),
    pytest.param(
        f"{RANKING} The objective order does not set priority, so safety leads only by its weight.",
        id="order-denied",
    ),
]


@pytest.mark.parametrize("explanation", ORDER_NOT_PRIORITY)
def test_objective_order_described_correctly_is_accepted(explanation):
    assert "OBJECTIVE_ORDER_AS_PRIORITY" not in _codes(explanation, _request())


def _cvar_request() -> RecommendationRequest:
    """skill_safety was admitted by CVaR alone (tail level 0.2); skill_efficiency by PDS (epsilon 0.05)."""

    region = CertifiedWeightRegion(
        certification_context=(0.25,),
        mdn_alpha=(2.0, 6.0),
        wx_support_directions=((1.0, 0.0), (0.0, 1.0)),
        wx_support_values=(0.7, 0.6),
    )
    cvar_skill = SkillEvidence(
        **{
            **_skill("skill_safety", 0.2, 0.8, -0.1).__dict__,
            "gate_type": "CVAR",
            "admission_margin": 0.3,
            "weight_region_type": "MDN_WX",
            "weight_region": region,
            "cvar_evidence": CvarEvidence(
                cvar_value=0.3, cvar_confidence=0.2, cvar_samples=1000, cvar_seed=7, base_margin=-0.2
            ),
        }
    )
    pds_skill = SkillEvidence(
        **{**_skill("skill_efficiency", 0.2, -0.1, 0.8).__dict__, "gate_type": "PDS", "epsilon": 0.05}
    )
    return RecommendationRequest(
        request_id="golden-cvar",
        created_at=datetime.now(timezone.utc).isoformat(),
        task_context={"scenario": "cvar regression set"},
        objective_weights=(ObjectiveWeight("safety", 0.8), ObjectiveWeight("efficiency", 0.2)),
        risk_budget=RiskBudget(),
        admitted_skills=(cvar_skill, pds_skill),
        evidence_label="SYNTHETIC",
    )


GATE_AND_VALUE_CLAIMS = [
    pytest.param("skill_safety was admitted by CVaR after its base gate PDS rejected it.", set(), id="cvar-admission"),
    pytest.param("skill_safety was admitted by the PDS-CVaR gate.", set(), id="pds-cvar-gate"),
    pytest.param("PDS rejected skill_safety, and CVaR admitted it.", set(), id="base-gate-rejection"),
    pytest.param("skill_efficiency passed the PDS gate.", set(), id="pds-skill-passed-pds"),
    pytest.param("skill_safety's gate_type is CVAR.", set(), id="gate-type-field"),
    pytest.param("A skill admitted by CDS or PDS holds a certificate.", set(), id="gate-list"),
    pytest.param("skill_safety was not admitted by PDS.", set(), id="negated-admission"),
    # From the CVaR live runs: the base gate given as the admitting gate.
    pytest.param("skill_safety was admitted by PDS.", {"GATE_MISMATCH"}, id="cvar-skill-admitted-by-pds"),
    pytest.param("skill_safety was admitted only by PDS.", {"GATE_MISMATCH"}, id="cvar-skill-admitted-only-by-pds"),
    pytest.param("skill_safety holds a CDS certificate.", {"GATE_MISMATCH"}, id="cvar-skill-cds-certificate"),
    pytest.param("skill_efficiency passed the CDS gate.", {"GATE_MISMATCH"}, id="pds-skill-passed-cds"),
    pytest.param("skill_safety has gate_type PDS.", {"GATE_MISMATCH"}, id="wrong-gate-type-field"),
    pytest.param("skill_efficiency has epsilon 0.05.", set(), id="epsilon"),
    pytest.param("skill_efficiency was admitted by PDS-ε with ε = 0.05.", set(), id="epsilon-symbol"),
    pytest.param("skill_safety's CVaR tail level is 0.2.", set(), id="tail-level"),
    pytest.param("Its cvar_confidence of 0.2 sets the tail.", set(), id="cvar-confidence-field"),
    pytest.param("The CVaR averages the lowest 20% of its scores.", set(), id="tail-as-percent"),
    pytest.param("The MDN's mdn_alpha is 2.0 and 6.0.", set(), id="mdn-alpha-is-not-a-tail"),
    # From the CVaR live runs: the tail level quoted as epsilon, and the reverse.
    pytest.param("skill_efficiency has epsilon 0.2.", {"EPSILON_MISMATCH"}, id="tail-level-as-epsilon"),
    pytest.param("The tail level α is 0.05.", {"TAIL_LEVEL_MISMATCH"}, id="epsilon-as-tail-level"),
    pytest.param("The CVaR averages the lowest 5% of its scores.", {"TAIL_LEVEL_MISMATCH"}, id="wrong-tail-percent"),
]


@pytest.mark.parametrize(("sentence", "expected"), GATE_AND_VALUE_CLAIMS)
def test_gates_epsilons_and_tail_levels_are_compared_with_the_request(sentence, expected):
    assert _codes(f"{RANKING} {sentence}", _cvar_request()) == expected


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("skill_safety passed the CDS gate, with epsilon 0.", set()),
        ("skill_safety was admitted by PDS.", {"GATE_MISMATCH"}),
        ("The tail level is 0.1.", {"TAIL_LEVEL_MISMATCH"}),
    ],
)
def test_a_request_without_cvar_checks_gates_and_values_too(sentence, expected):
    assert _codes(f"{RANKING} {sentence}") == expected


def _cds_and_pds_request() -> RecommendationRequest:
    """skill_safety admitted by CDS, skill_efficiency by PDS (epsilon 0.05)."""

    pds_skill = SkillEvidence(
        **{**_skill("skill_efficiency", 0.2, -0.1, 0.8).__dict__, "gate_type": "PDS", "epsilon": 0.05}
    )
    return dataclasses.replace(
        _request(), risk_budget=RiskBudget(), admitted_skills=(_skill("skill_safety", 0.2, 0.8, -0.1), pds_skill)
    )


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        # From the stored CVaR replies: an excepted skill read as the subject of "passed CDS".
        ("All passed CDS except skill_efficiency, which passed PDS.", set()),
        ("All passed CDS but skill_efficiency, which passed PDS.", set()),
        ("Every skill except skill_efficiency passed CDS.", set()),
        ("Both skills passed SubRep certification, skill_efficiency through PDS.", set()),
        ("All passed CDS except skill_efficiency, which passed CDS.", {"GATE_MISMATCH"}),
        ("All passed CDS except skill_safety, which passed PDS.", {"GATE_MISMATCH"}),
        ("skill_efficiency passed CDS.", {"GATE_MISMATCH"}),
    ],
)
def test_a_skill_excepted_from_a_gate_claim_is_not_its_subject(sentence, expected):
    assert _codes(f"{RANKING} {sentence}", _cds_and_pds_request()) == expected


def test_a_cvar_skill_with_no_base_rejection_may_be_said_to_pass_its_base_gate():
    request = _cvar_request()
    cvar_skill, other = request.admitted_skills
    alone = dataclasses.replace(
        cvar_skill, cvar_evidence=dataclasses.replace(cvar_skill.cvar_evidence, base_margin=None)
    )
    decided_alone = dataclasses.replace(request, admitted_skills=(alone, other))
    sentence = f"{RANKING} skill_safety passed the PDS gate."

    assert _codes(sentence, request) == {"GATE_MISMATCH"}
    assert _codes(sentence, decided_alone) == set()
    assert _codes(f"{RANKING} skill_safety was admitted by CDS.", decided_alone) == set()


def test_epsilon_and_tail_level_named_in_the_task_context_are_accepted():
    request = dataclasses.replace(_request(), task_context={"pds_epsilon": 0.15, "cvar_tail_level": 0.25})

    assert _codes(f"{RANKING} The PDS epsilon is 0.15 and the CVaR tail level is 0.25.", request) == set()
    assert _codes(f"{RANKING} The CVaR tail level is 0.15.", request) == {"TAIL_LEVEL_MISMATCH"}


SAFETY_DELTAS = "skill_safety has a safety delta of 0.8 and an efficiency delta of -0.1."
EFFICIENCY_DELTAS = "skill_efficiency has a safety delta of -0.1 and an efficiency delta of 0.8."

MISSING_DELTAS = [
    pytest.param(f"{RANKING} {SAFETY_DELTAS} {EFFICIENCY_DELTAS}", set(), id="both-skills-complete"),
    # From the live retries: the runner-up's deltas left out, or every delta left out.
    pytest.param(f"{RANKING} {SAFETY_DELTAS}", {"MISSING_SKILL_DELTAS"}, id="runner-up-left-out"),
    pytest.param(RANKING, {"MISSING_SKILL_DELTAS"}, id="no-deltas"),
    pytest.param(
        f"{RANKING} skill_safety has a safety delta of 0.8. {EFFICIENCY_DELTAS}",
        {"MISSING_SKILL_DELTAS"},
        id="one-objective-left-out",
    ),
    # Wordings of complete live answers.
    pytest.param(
        f"{RANKING} skill_safety leads on the safety objective (delta 0.8) while its efficiency "
        f"objective delta is -0.1; {EFFICIENCY_DELTAS}",
        set(),
        id="bracketed-and-is-forms",
    ),
    pytest.param(
        f"{RANKING} skill_safety gains 0.8 on safety and loses 0.1 on efficiency. {EFFICIENCY_DELTAS}",
        set(),
        id="gain-and-loss-form",
    ),
]


@pytest.mark.parametrize(("explanation", "expected"), MISSING_DELTAS)
def test_the_selected_and_runner_up_deltas_must_be_given(explanation, expected):
    assert _all_codes(explanation) & {"MISSING_SKILL_DELTAS"} == expected


def test_a_sole_skill_needs_only_its_own_deltas_named_once():
    explanation = (
        "Using synthetic evidence, skill_safety was selected with a score of 0.64; it is the only "
        "admitted skill. Its objective deltas: safety +0.8, efficiency -0.1."
    )
    request = _scenario_request("mixed_exclusions")

    assert "MISSING_SKILL_DELTAS" not in _all_codes(explanation, request)


def test_an_abstention_and_an_advisory_concern_need_no_deltas():
    from integration.omegaclaw.claims import claim_findings

    abstention = _scenario_request("no_admissible_options")
    assert "MISSING_SKILL_DELTAS" not in _all_codes(
        "Using synthetic evidence, no recommendation was made: SubRep found no admissible skill.",
        abstention,
    )
    assert claim_findings(_request(), "the two admitted scores are close.") == []


SKILL_COUNTS = [
    # The golden request has 2 admitted skills and 5 excluded ones, one per stage.
    pytest.param("Two admitted skills were ranked.", set(), id="admitted-count"),
    pytest.param("Five skills were excluded.", set(), id="excluded-count"),
    pytest.param("Of the seven skills, two were admitted.", set(), id="total-count"),
    pytest.param("One skill was excluded by the operator.", set(), id="one-stage-count"),
    pytest.param("No skills were executed.", set(), id="no-skills"),
    pytest.param("SubRep selects one skill, skill_safety.", set(), id="one-skill-is-the-selection"),
    pytest.param("Four other skills were excluded.", set(), id="other-leaves-one-out"),
    pytest.param("The top two skills were ranked.", set(), id="top-two"),
    # From the CVaR live runs: a count that matches no group.
    pytest.param("Six skills were excluded.", {"SKILL_COUNT_MISMATCH"}, id="wrong-excluded-count"),
    pytest.param("Three admitted skills were ranked.", {"SKILL_COUNT_MISMATCH"}, id="wrong-admitted-count"),
    pytest.param("8 skills were considered.", {"SKILL_COUNT_MISMATCH"}, id="wrong-count-in-digits"),
    # A count that names its group must count that group, not another of the same size.
    pytest.param("Two skills were admitted.", set(), id="admitted-named-after"),
    pytest.param("Five excluded skills were listed.", set(), id="excluded-named-before"),
    pytest.param("Five skills were rejected.", set(), id="rejected-count"),
    pytest.param("Two eligible skills were compared.", set(), id="eligible-count"),
    pytest.param("Four other skills were excluded.", set(), id="other-excluded-leaves-one-out"),
    pytest.param("Five admitted skills were ranked.", {"SKILL_COUNT_MISMATCH"}, id="swapped-admitted-before"),
    pytest.param("Five skills were admitted.", {"SKILL_COUNT_MISMATCH"}, id="swapped-admitted-after"),
    pytest.param("Five ranked skills were compared.", {"SKILL_COUNT_MISMATCH"}, id="swapped-ranked"),
    pytest.param("Two excluded skills were listed.", {"SKILL_COUNT_MISMATCH"}, id="swapped-excluded-before"),
    pytest.param("Two skills were excluded.", {"SKILL_COUNT_MISMATCH"}, id="swapped-excluded-after"),
    pytest.param("Seven skills were admitted.", {"SKILL_COUNT_MISMATCH"}, id="total-is-not-admitted"),
    # From the stored CVaR replies: a count of the skills listed after it.
    pytest.param(
        "Four skills were excluded (operator_pick, rejected_candidate, narrow_region and risky_pds).",
        set(), id="count-of-its-list",
    ),
    pytest.param(
        "Four skills were excluded by SubRep (operator_pick, rejected_candidate, narrow_region, risky_pds).",
        set(), id="count-of-its-list-after-words",
    ),
    pytest.param(
        "Four skills were excluded (operator_pick, rejected_candidate, narrow_region).",
        {"SKILL_COUNT_MISMATCH"}, id="count-longer-than-its-list",
    ),
    pytest.param(
        "Four admitted skills (skill_safety, skill_efficiency, operator_pick, risky_pds) were ranked.",
        set(), id="count-of-its-list-before-the-verb",
    ),
]


@pytest.mark.parametrize(("sentence", "expected"), SKILL_COUNTS)
def test_a_number_of_skills_must_count_a_group_of_the_request(sentence, expected):
    assert _codes(f"{RANKING} {sentence}") == expected


CVAR_ADMISSIONS = [
    # skill_safety, the selected skill, was admitted by CVaR alone; skill_efficiency by PDS.
    pytest.param("skill_safety was admitted by CVaR after its base gate PDS rejected it.", False, id="stated"),
    pytest.param("skill_safety ranks first. It was admitted by CVaR.", False, id="stated-of-the-skill-named-last"),
    pytest.param("The selected skill was admitted by the CVaR gate.", False, id="the-selected-skill"),
    pytest.param("CVaR admitted skill_safety after PDS rejected it.", False, id="cvar-admitted"),
    pytest.param("skill_safety passed the CVaR gate.", False, id="passed-the-gate"),
    pytest.param("skill_safety was admitted only by CVaR.", False, id="admitted-only-by"),
    pytest.param("PDS rejected skill_safety, and CVaR admitted it.", False, id="it-in-the-next-clause"),
    pytest.param("", True, id="not-mentioned"),
    pytest.param("CVaR is a risk measure.", True, id="cvar-named-without-an-admission"),
    # From the stored CVaR replies: the gate-failure wording names CVaR in most explanations.
    pytest.param(
        "rejected_candidate failed the SubRep certification gates (CDS, PDS or CVaR), so it holds no certificate.",
        True, id="gate-failure-wording",
    ),
    pytest.param("skill_safety was not admitted by CVaR.", True, id="negated"),
    pytest.param("skill_efficiency was admitted by CVaR.", True, id="another-skill"),
    pytest.param("skill_safety ranks first. skill_efficiency was admitted by CVaR.", True, id="another-skill-named-last"),
    pytest.param("skill_safety was admitted by PDS.", True, id="another-gate"),
]


@pytest.mark.parametrize(("sentence", "omitted"), CVAR_ADMISSIONS)
def test_a_cvar_selection_must_be_said_to_be_admitted_by_cvar(sentence, omitted):
    codes = _all_codes(f"{RANKING} {sentence}", _cvar_request())

    assert ("CVAR_ADMISSION_NOT_STATED" in codes) is omitted


def test_a_selection_by_another_gate_need_not_mention_cvar():
    assert "CVAR_ADMISSION_NOT_STATED" not in _all_codes(RANKING)


def test_a_count_of_the_exclusions_for_one_reason_is_accepted():
    request = dataclasses.replace(
        _request(),
        exclusions=tuple(
            SkillExclusion(skill_id, code, "Golden regression exclusion.", evidence_label="SYNTHETIC")
            # Groups of 2 (gate failures), 4 (re-verification failures) and 6 (all of them).
            for skill_id, code in (
                ("e1", "GATE_FAILED"), ("e2", "GATE_FAILED"),
                ("r1", "LIBRARY_REVERIFICATION_FAILED"), ("r2", "LIBRARY_REVERIFICATION_FAILED"),
                ("r3", "LIBRARY_REVERIFICATION_FAILED"), ("r4", "LIBRARY_REVERIFICATION_FAILED"),
            )
        ),
    )

    assert _codes(f"{RANKING} Four skills (r1 to r4) failed library reverification.", request) == set()
    assert _codes(f"{RANKING} SubRep selects one skill, skill_safety.", request) == set()
    assert _codes(f"{RANKING} Seven skills failed library reverification.", request) == {"SKILL_COUNT_MISMATCH"}
    assert _codes(f"{RANKING} Four skills were excluded after library reverification.", request) == set()
    assert _codes(f"{RANKING} Four admitted skills were ranked.", request) == {"SKILL_COUNT_MISMATCH"}
