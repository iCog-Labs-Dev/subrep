from __future__ import annotations

from datetime import datetime, timezone

import pytest

from integration.omegaclaw.contracts import (
    EXCLUSION_REASONS,
    EXCLUSION_STAGES,
    REQUEST_SCHEMA_VERSION,
    AdvisoryConcern,
    CertificateProvenance,
    CertifiedWeightRegion,
    CvarEvidence,
    ObjectiveWeight,
    RecommendationOutcome,
    RecommendationRequest,
    RiskBudget,
    SkillEvidence,
    SkillExclusion,
    SubRepDecision,
)


def _skill(**changes) -> SkillEvidence:
    values = {
        "skill_id": "safe_skill",
        "score": 1.5,
        "delta_r": 1.0,
        "objective_deltas": {"safety": 0.6, "fuel": 0.2},
        "gate_type": "CDS",
        "admission_margin": 1.2,
        "epsilon": 0.0,
        "weight_region_type": "FULL_SIMPLEX",
        "evidence_label": "OBSERVED",
    }
    values.update(changes)
    return SkillEvidence(**values)


def _request(skill: SkillEvidence | None = None, **changes) -> RecommendationRequest:
    values = {
        "request_id": "request-1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task_context": {"task": "land safely"},
        "objective_weights": (
            ObjectiveWeight("safety", 0.75),
            ObjectiveWeight("fuel", 0.25),
        ),
        "risk_budget": RiskBudget(max_certificate_epsilon=0.0),
        "admitted_skills": (skill or _skill(),),
    }
    values.update(changes)
    return RecommendationRequest(**values)


def test_request_rejects_candidate_that_exceeds_risk_budget():
    skill = _skill(
        gate_type="PDS",
        epsilon=0.2,
        score=1.5,
    )

    with pytest.raises(ValueError, match="max_certificate_epsilon"):
        _request(skill)


def test_request_rejects_mixed_synthetic_and_observed_labels():
    with pytest.raises(ValueError, match="evidence_label"):
        _request(evidence_label="SYNTHETIC")


def test_request_requires_timezone_aware_timestamp():
    with pytest.raises(ValueError, match="timezone"):
        _request(created_at="2026-09-20T12:00:00")


def test_skill_rejects_unknown_gate_and_weight_region():
    with pytest.raises(ValueError, match="gate_type"):
        _skill(gate_type="UNKNOWN")
    with pytest.raises(ValueError, match="weight_region_type"):
        _skill(weight_region_type="UNKNOWN")


def test_risk_budget_rejects_negative_minimum_margin():
    with pytest.raises(ValueError, match="minimum_admission_margin"):
        RiskBudget(minimum_admission_margin=-0.1)


def test_expected_selection_uses_lexical_tie_breaker():
    tied = _skill(skill_id="zeta_skill")
    lexical_winner = _skill(skill_id="alpha_skill")
    request = _request(admitted_skills=(tied, lexical_winner))

    assert request.subrep_decision.selected_skill_id == "alpha_skill"


def test_serialized_request_separates_selection_from_audit_evidence():
    payload = _request().to_dict()

    assert payload["mode"] == "EXPLANATION_ONLY"
    assert payload["objective_order"] == ["safety", "fuel"]
    assert payload["subrep_decision"]["selected_skill_id"] == "safe_skill"
    assert payload["subrep_decision"]["selected_score"] == 1.5
    assert payload["admitted_skills"]["safe_skill"] == {
        "skill_id": "safe_skill",
        "final_selection_score": 1.5,
    }
    assert "certificate_admission_margin" not in payload["admitted_skills"]["safe_skill"]
    assert (
        payload["audit_only_certificate_evidence"]["skills"]["safe_skill"]
        ["certificate_admission_margin"]
        == 1.2
    )


def test_subrep_decision_precomputes_runner_up_and_gap():
    runner_up = _skill(skill_id="runner_skill", score=1.0, delta_r=0.5)
    request = _request(admitted_skills=(_skill(), runner_up))

    assert request.subrep_decision.selected_skill_id == "safe_skill"
    assert request.subrep_decision.runner_up_skill_id == "runner_skill"
    assert request.subrep_decision.runner_up_score == 1.0
    assert request.subrep_decision.score_gap == 0.5


def test_valid_evidence_refs_include_decision_and_objective_paths():
    refs = _request().valid_evidence_refs()

    assert "subrep_decision.selected_score" in refs
    assert "explanation_evidence.objective_weights.safety" in refs
    assert "explanation_evidence.skills.safe_skill.objective_deltas.safety" in refs


def test_request_rejects_caller_supplied_decision_that_changes_winner():
    tampered_decision = SubRepDecision(
        selected_skill_id="other_skill",
        selected_score=1.5,
        runner_up_skill_id=None,
        runner_up_score=None,
        score_gap=None,
        abstain=False,
    )

    with pytest.raises(ValueError, match="does not match"):
        _request(subrep_decision=tampered_decision)


def test_request_copies_and_freezes_nested_evidence():
    task_context = {"mission": {"phases": ["approach", "land"]}}
    objective_deltas = {"safety": 0.6, "fuel": 0.2}
    skill = _skill(objective_deltas=objective_deltas)
    request = _request(skill=skill, task_context=task_context)

    task_context["mission"]["phases"].append("mutated")
    objective_deltas["safety"] = -10.0

    assert request.to_dict()["task_context"] == {
        "mission": {"phases": ["approach", "land"]}
    }
    assert request.admitted_skills[0].objective_deltas["safety"] == 0.6
    with pytest.raises(TypeError):
        request.task_context["mission"] = {}
    with pytest.raises(TypeError):
        request.admitted_skills[0].objective_deltas["safety"] = -10.0


def test_exclusion_rejects_an_unknown_reason_code():
    with pytest.raises(ValueError, match="reason_code must be one of"):
        SkillExclusion(skill_id="other", reason_code="REMOVED", reason="Unknown cause.")


def test_request_states_the_stage_of_every_exclusion():
    request = _request(
        exclusions=(
            SkillExclusion("operator_pick", "OPERATOR_EXCLUSION", "Operator instruction."),
            SkillExclusion("failed_gate", "GATE_FAILED", "Failed CDS and PDS."),
        )
    )

    exclusions = {item["skill_id"]: item for item in request.to_dict()["exclusions"]}

    assert exclusions["operator_pick"]["stage"] == "OPERATOR"
    assert "not a certification" in exclusions["operator_pick"]["stage_description"]
    assert exclusions["failed_gate"]["stage"] == "CERTIFICATION"
    assert "exclusions.0.stage" in request.valid_evidence_refs()


def test_every_stage_except_certification_says_it_is_not_a_certification_failure():
    for code, reason in EXCLUSION_REASONS.items():
        assert reason.stage in EXCLUSION_STAGES
        assert "'" not in reason.description, code
        if reason.stage == "CERTIFICATION":
            assert "certif" in reason.description.lower(), code
        else:
            assert "not a certification" in reason.description, code


def test_evidence_label_and_whole_sections_can_be_cited():
    # Live answers cited these; they exist in the request, so they are valid references.
    refs = _request().valid_evidence_refs()

    assert {"evidence_label", "objective_order", "admitted_skills", "subrep_decision"} <= refs
    assert "objective_order.0" in refs


def test_an_empty_section_can_be_cited_in_an_abstention():
    refs = _request(admitted_skills=()).valid_evidence_refs()

    assert "admitted_skills" in refs
    assert "subrep_decision.reason_code" in refs


@pytest.mark.parametrize(
    "reference",
    ["explanation_evidence.objective_order", "exclusions[0].stage", "subrep_decision.winner"],
)
def test_paths_that_do_not_exist_are_still_rejected(reference):
    assert reference not in _request().valid_evidence_refs()


def test_advisory_evidence_refs_given_as_a_string_are_rejected_as_not_an_array():
    with pytest.raises(ValueError, match="evidence_refs must be an array"):
        AdvisoryConcern("SMALL_SCORE_GAP", "The gap is small.", "subrep_decision.score_gap")


def test_bracket_indexes_in_advisory_evidence_refs_are_stored_dotted():
    concern = AdvisoryConcern("SMALL_SCORE_GAP", "The gap is small.", ["exclusions[0].stage", "a[10].b[2]"])

    assert concern.evidence_refs == ("exclusions.0.stage", "a.10.b.2")


@pytest.mark.parametrize(
    ("status", "explanation", "available"),
    [
        ("accepted", "SubRep selected safe_skill.", True),
        ("abstained", "SubRep abstained.", True),
        ("invalid_response", None, False),
        ("backend_error", None, False),
        ("request_error", None, False),
    ],
)
def test_outcome_states_whether_an_explanation_is_available(status, explanation, available):
    outcome = RecommendationOutcome(request_id="r", status=status, explanation=explanation)

    assert outcome.explanation_available is available
    assert outcome.to_dict()["explanation_available"] is available


@pytest.mark.parametrize(
    ("status", "explanation"),
    [
        ("accepted", None),
        ("abstained", None),
        ("invalid_response", "text that was rejected"),
        ("backend_error", "text with no answer behind it"),
        ("request_error", "text for a request that was never sent"),
    ],
)
def test_outcome_rejects_an_explanation_that_contradicts_its_status(status, explanation):
    with pytest.raises(ValueError, match=status):
        RecommendationOutcome(request_id="r", status=status, explanation=explanation)


def _provenance(**changes) -> CertificateProvenance:
    values = {
        "environment": "MO-LunarLander-v3",
        "baseline_id": "idle",
        "episode_length": 400,
        "seed": 7,
        "gamma": 0.99,
        "timestamp": "2026-12-01T10:00:00+00:00",
        "version": "1.0",
    }
    values.update(changes)
    return CertificateProvenance(**values)


def test_request_sends_the_three_kinds_of_context_apart():
    request = _request(
        _skill(provenance=_provenance()),
        user_requirements={"fuel_limit": "land with at least 20% fuel left"},
        assumptions={"wind": "calm, as in certification"},
    )

    context = request.to_dict()["context"]

    assert context["certificate_records"]["safe_skill"]["environment"] == "MO-LunarLander-v3"
    assert context["certificate_records"]["safe_skill"]["seed"] == 7
    assert context["user_requirements"] == {"fuel_limit": "land with at least 20% fuel left"}
    assert context["assumptions"] == {"wind": "calm, as in certification"}
    refs = request.valid_evidence_refs()
    assert "context.user_requirements.fuel_limit" in refs
    assert "context.certificate_records.safe_skill.gamma" in refs


def test_request_without_context_sends_empty_groups():
    context = _request().to_dict()["context"]

    assert context == {"certificate_records": {}, "user_requirements": {}, "assumptions": {}}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        pytest.param({"user_requirements": {"a.b": "x"}}, "without dots", id="dotted-id"),
        pytest.param({"assumptions": {"": "x"}}, "without dots", id="blank-id"),
        pytest.param({"assumptions": {"wind speed": "x"}}, "identifiers", id="space-in-id"),
        pytest.param(
            {"user_requirements": {"wind": "calm"}, "assumptions": {"wind": "calm"}},
            "both a user requirement and an assumption",
            id="in-both-groups",
        ),
        pytest.param({"assumptions": {"x": float("nan")}}, "assumptions", id="not-json"),
        pytest.param({"user_requirements": ["fuel"]}, "must be a mapping", id="not-a-mapping"),
    ],
)
def test_request_rejects_invalid_context(changes, message):
    with pytest.raises(ValueError, match=message):
        _request(**changes)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        pytest.param({"gamma": 1.5}, "gamma", id="gamma-above-one"),
        pytest.param({"seed": True}, "seed", id="bool-seed"),
        pytest.param({"episode_length": 0}, "episode_length", id="no-episodes"),
        pytest.param({"timestamp": "yesterday"}, "timestamp", id="bad-timestamp"),
        pytest.param({"environment": " "}, "environment", id="blank-environment"),
    ],
)
def test_provenance_rejects_invalid_values(changes, message):
    with pytest.raises(ValueError, match=message):
        _provenance(**changes)


@pytest.mark.parametrize(
    ("changes", "path"),
    [
        pytest.param({"task_context": {1: "a"}}, "task_context", id="int-key"),
        pytest.param({"task_context": {1: "a", "b": 2}}, "task_context", id="mixed-keys"),
        pytest.param({"task_context": {"a": [{None: 1}]}}, r"task_context\.a\.0", id="nested-null-key"),
        pytest.param({"user_requirements": {"fuel": {2: "x"}}}, r"user_requirements\.fuel", id="requirement"),
        pytest.param({"assumptions": {"wind": {1.5: "x"}}}, r"assumptions\.wind", id="assumption"),
    ],
)
def test_request_rejects_keys_that_are_not_strings(changes, path):
    # JSON would turn 1 into "1" (and two such keys into one), MeTTa cannot name a field 1,
    # and mixed keys cannot be sorted for the prompt or the audit, so the request refuses them.
    with pytest.raises(ValueError, match=rf"{path} keys must be strings"):
        _request(**changes)


def test_request_accepts_any_string_key():
    request = _request(task_context={"recent history": [{"a.b": 1, "": None}]})

    assert request.to_dict()["task_context"] == {"recent history": [{"a.b": 1, "": None}]}


def _region(**changes) -> CertifiedWeightRegion:
    values = {
        "certification_context": (0.25, -1.5, 3.0),
        "mdn_alpha": (2.0, 6.0),
        "wx_support_directions": ((1.0, 0.0), (0.0, 1.0)),
        "wx_support_values": (0.7, 0.6),
    }
    values.update(changes)
    return CertifiedWeightRegion(**values)


def test_a_regional_certificate_sends_its_region_as_audit_only_evidence():
    skill = _skill(weight_region_type="MDN_WX", weight_region=_region())

    evidence = _request(skill).to_dict()["audit_only_certificate_evidence"]["skills"]["safe_skill"]

    assert evidence["weight_region_type"] == "MDN_WX"
    assert evidence["certification_context"] == [0.25, -1.5, 3.0]
    assert evidence["mdn_alpha"] == [2.0, 6.0]
    assert evidence["wx_support_directions"] == [[1.0, 0.0], [0.0, 1.0]]
    assert evidence["wx_support_values"] == [0.7, 0.6]


def test_a_full_simplex_certificate_sends_no_region_fields():
    evidence = _request().to_dict()["audit_only_certificate_evidence"]["skills"]["safe_skill"]

    assert set(evidence) == {
        "gate_type", "certificate_admission_margin", "epsilon", "weight_region_type"
    }


def test_a_region_accepts_numpy_values():
    import numpy as np

    region = _region(
        mdn_alpha=np.asarray([2.0, 6.0], dtype=np.float32),
        wx_support_directions=np.eye(2),
        wx_support_values=np.asarray([0.7, 0.6]),
    )

    assert region.wx_support_directions == ((1.0, 0.0), (0.0, 1.0))
    assert all(type(value) is float for value in region.mdn_alpha)


def test_a_regional_certificate_without_its_region_is_refused():
    with pytest.raises(ValueError, match="MDN_WX skill 'safe_skill' needs its weight_region"):
        _skill(weight_region_type="MDN_WX")


def test_a_full_simplex_certificate_with_a_region_is_refused():
    with pytest.raises(ValueError, match="FULL_SIMPLEX skill 'safe_skill' cannot have a weight_region"):
        _skill(weight_region=_region())


def test_a_region_for_another_number_of_objectives_is_refused():
    region = _region(
        mdn_alpha=(1.0, 1.0, 1.0),
        wx_support_directions=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        wx_support_values=(0.5, 0.5, 0.5),
    )
    with pytest.raises(ValueError, match="3 objectives but 'safe_skill' has 2"):
        _skill(weight_region_type="MDN_WX", weight_region=region)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        pytest.param({"certification_context": ()}, "certification_context must not be empty", id="no-context"),
        pytest.param({"certification_context": (float("nan"),)}, "certification_context must be finite", id="nan-context"),
        pytest.param({"mdn_alpha": (0.0, 1.0)}, "mdn_alpha must be positive", id="zero-alpha"),
        pytest.param({"mdn_alpha": (1.0,)}, "mdn_alpha has 1 values", id="short-alpha"),
        pytest.param({"wx_support_values": (1.2, 0.5)}, r"wx_support_values must be in \[0, 1\]", id="bound-above-one"),
        pytest.param({"wx_support_values": (0.3, 0.3)}, "sum to at least 1", id="empty-region"),
        pytest.param({"wx_support_directions": ((1.0, 0.0),)}, "wx_support_directions must be 2 rows", id="missing-row"),
        pytest.param({"wx_support_directions": ((1.0, 0.0), (0.0, float("inf")))}, "wx_support_directions must be finite", id="inf-direction"),
        pytest.param({"wx_support_values": ("0.7", 0.6)}, "wx_support_values must be finite numbers", id="string-value"),
        pytest.param({"certification_context": None}, "certification_context must be finite numbers", id="missing-context"),
    ],
)
def test_a_malformed_region_is_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        _region(**changes)


def _cvar_evidence(**changes) -> CvarEvidence:
    values = {
        "cvar_value": 0.3,
        "cvar_confidence": 0.1,
        "cvar_samples": 1000,
        "cvar_seed": 7,
        "base_margin": -0.2,
    }
    values.update(changes)
    return CvarEvidence(**values)


def _cvar_skill(**changes) -> SkillEvidence:
    values = {
        "gate_type": "CVAR",
        "admission_margin": 0.3,
        "epsilon": 0.1,
        "weight_region_type": "MDN_WX",
        "weight_region": _region(),
        "cvar_evidence": _cvar_evidence(),
    }
    values.update(changes)
    return _skill(**values)


def test_a_cvar_skill_sends_its_cvar_evidence_as_audit_only_evidence():
    request = _request(_cvar_skill(), risk_budget=RiskBudget())

    evidence = request.to_dict()["audit_only_certificate_evidence"]["skills"]["safe_skill"]

    assert evidence["gate_type"] == "CVAR"
    assert evidence["certificate_admission_margin"] == evidence["cvar_value"] == 0.3
    assert (evidence["cvar_confidence"], evidence["cvar_samples"], evidence["cvar_seed"]) == (0.1, 1000, 7)
    assert evidence["base_margin"] == -0.2
    assert evidence["weight_region_type"] == "MDN_WX"
    assert evidence["mdn_alpha"] == [2.0, 6.0]
    assert request.subrep_decision.selected_skill_id == "safe_skill"


def test_a_cvar_skill_needs_its_evidence_an_mdn_region_and_its_cvar_value_as_margin():
    with pytest.raises(ValueError, match="CVAR skill 'safe_skill' needs its cvar_evidence"):
        _cvar_skill(cvar_evidence=None)
    with pytest.raises(ValueError, match="must be MDN_WX"):
        _cvar_skill(weight_region_type="FULL_SIMPLEX", weight_region=None)
    with pytest.raises(ValueError, match="admission_margin must equal its cvar_value"):
        _cvar_skill(admission_margin=0.4)


@pytest.mark.parametrize("gate_type", ["CDS", "PDS"])
def test_only_a_cvar_skill_carries_cvar_evidence(gate_type):
    with pytest.raises(ValueError, match=f"{gate_type} skill 'safe_skill' cannot have cvar_evidence"):
        _skill(gate_type=gate_type, cvar_evidence=_cvar_evidence())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        pytest.param({"cvar_value": -0.1}, "cvar_value must be non-negative", id="negative-value"),
        pytest.param({"cvar_confidence": 0.0}, r"cvar_confidence must be in \(0, 1\]", id="zero-tail"),
        pytest.param({"cvar_confidence": 1.5}, r"cvar_confidence must be in \(0, 1\]", id="tail-above-one"),
        pytest.param({"cvar_samples": 5}, "cvar_samples must be at least 10", id="few-samples"),
        pytest.param({"cvar_samples": True}, "cvar_samples must be an integer", id="bool-samples"),
        pytest.param({"cvar_seed": -1}, "cvar_seed must be non-negative", id="negative-seed"),
        pytest.param({"base_margin": float("inf")}, "base_margin must be finite", id="non-finite-base-margin"),
    ],
)
def test_malformed_cvar_evidence_is_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        _cvar_evidence(**changes)


@pytest.mark.parametrize("base_margin", [-0.2, 0.0, 0.3])
def test_cvar_evidence_accepts_a_base_margin_of_any_sign(base_margin):
    """Negative when the base gate rejected the skill; 0 or more when CVaR alone decided."""
    assert _cvar_evidence(base_margin=base_margin).to_dict()["base_margin"] == base_margin


def test_cvar_evidence_without_a_base_margin_sends_none():
    assert "base_margin" not in _cvar_evidence(base_margin=None).to_dict()


def test_the_request_schema_is_v5_and_a_request_without_cvar_reads_as_before():
    assert REQUEST_SCHEMA_VERSION == "subrep.omegaclaw.explanation.request.v5"
    with pytest.raises(ValueError, match="unsupported request schema_version"):
        _request(schema_version="subrep.omegaclaw.explanation.request.v4")

    pds_skill = _skill(skill_id="pds_skill", gate_type="PDS", delta_r=0.5, score=1.0, epsilon=0.1)
    request = _request(admitted_skills=(_skill(), pds_skill), risk_budget=RiskBudget())
    for evidence in request.to_dict()["audit_only_certificate_evidence"]["skills"].values():
        assert set(evidence) == {
            "gate_type", "certificate_admission_margin", "epsilon", "weight_region_type"
        }
