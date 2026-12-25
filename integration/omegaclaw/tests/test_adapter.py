from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone

import pytest

from integration.omegaclaw.adapter import (
    EXCLUSION_STAGE_RULES,
    EXPLANATION_TARGET_CHARS,
    OmegaRecommendationAdapter,
    build_correction_prompt,
    build_recommendation_prompt,
)
from integration.omegaclaw.audit import JsonlAuditStore
from integration.omegaclaw.websocket_gateway import OmegaGatewayError, OmegaGatewayTimeout
from integration.omegaclaw.contracts import (
    AUDIT_SCHEMA_VERSION,
    CertificateProvenance,
    CertifiedWeightRegion,
    CvarEvidence,
    EXCLUSION_STAGES,
    INTEGRATION_MODE,
    MAX_EXPLANATION_CHARS,
    RESPONSE_SCHEMA_VERSION,
    SELECTION_BASIS,
    ObjectiveWeight,
    RecommendationRequest,
    RiskBudget,
    SkillEvidence,
    SkillExclusion,
)


class StaticBackend:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error

    def complete(self, prompt, request_id, timeout_seconds):
        assert request_id in prompt
        assert timeout_seconds > 0
        if self.error is not None:
            raise self.error
        return self.response


def _request() -> RecommendationRequest:
    return RecommendationRequest(
        request_id="request-1",
        created_at=datetime.now(timezone.utc).isoformat(),
        task_context={"task": "land safely"},
        objective_weights=(
            ObjectiveWeight("safety", 0.75),
            ObjectiveWeight("fuel", 0.25),
        ),
        risk_budget=RiskBudget(max_certificate_epsilon=0.0),
        admitted_skills=(
            SkillEvidence(
                skill_id="safe_skill",
                score=1.5,
                delta_r=1.0,
                objective_deltas={"safety": 0.6, "fuel": 0.2},
                gate_type="CDS",
                admission_margin=1.2,
                epsilon=0.0,
                weight_region_type="FULL_SIMPLEX",
            ),
        ),
    )


def _request_with_runner() -> RecommendationRequest:
    request = _request()
    runner = SkillEvidence(
        skill_id="runner_skill",
        score=1.0,
        delta_r=0.5,
        objective_deltas={"safety": 0.6, "fuel": 0.2},
        gate_type="CDS",
        admission_margin=0.8,
        epsilon=0.0,
        weight_region_type="FULL_SIMPLEX",
    )
    return RecommendationRequest(
        request_id=request.request_id,
        created_at=request.created_at,
        task_context=request.task_context,
        objective_weights=request.objective_weights,
        risk_budget=request.risk_budget,
        admitted_skills=request.admitted_skills + (runner,),
    )


def _request_with_selected_skill(**skill_changes) -> RecommendationRequest:
    request = _request()
    values = {
        "skill_id": "safe_skill",
        "score": 1.5,
        "delta_r": 1.0,
        "objective_deltas": {"safety": 0.6, "fuel": 0.2},
        "gate_type": "CDS",
        "admission_margin": 1.2,
        "epsilon": 0.0,
        "weight_region_type": "FULL_SIMPLEX",
    }
    values.update(skill_changes)
    skill = SkillEvidence(**values)
    return RecommendationRequest(
        request_id=request.request_id,
        created_at=request.created_at,
        task_context=request.task_context,
        objective_weights=request.objective_weights,
        risk_budget=RiskBudget(max_certificate_epsilon=max(0.0, skill.epsilon)),
        admitted_skills=(skill,),
    )


def _request_with_excluded_skill() -> RecommendationRequest:
    request = _request()
    return RecommendationRequest(
        request_id=request.request_id,
        created_at=request.created_at,
        task_context=request.task_context,
        objective_weights=request.objective_weights,
        risk_budget=request.risk_budget,
        admitted_skills=request.admitted_skills,
        exclusions=(
            SkillExclusion(
                skill_id="excluded_skill",
                reason_code="OPERATOR_EXCLUSION",
                reason="Excluded before ranking.",
            ),
        ),
    )


def _synthetic_request() -> RecommendationRequest:
    request = _request()
    skill = request.admitted_skills[0]
    return RecommendationRequest(
        request_id=request.request_id,
        created_at=request.created_at,
        task_context=request.task_context,
        objective_weights=request.objective_weights,
        risk_budget=request.risk_budget,
        admitted_skills=(
            SkillEvidence(
                skill_id=skill.skill_id,
                score=skill.score,
                delta_r=skill.delta_r,
                objective_deltas=skill.objective_deltas,
                gate_type=skill.gate_type,
                admission_margin=skill.admission_margin,
                epsilon=skill.epsilon,
                weight_region_type=skill.weight_region_type,
                evidence_label="SYNTHETIC",
            ),
        ),
        evidence_label="SYNTHETIC",
    )


# A complete explanation gives the selected skill's deltas (MISSING_SKILL_DELTAS).
SAFE_DELTAS = " safe_skill has a safety delta of 0.6 and a fuel delta of 0.2."


def _response(**changes) -> str:
    payload = {
        "schema_version": RESPONSE_SCHEMA_VERSION,
        "request_id": "request-1",
        "selected_skill_id": "safe_skill",
        "abstain": False,
        "mode": INTEGRATION_MODE,
        "selection_basis": SELECTION_BASIS,
        "explanation": "safe_skill was selected by SubRep with a score of 1.5." + SAFE_DELTAS,
        "evidence_refs": ["subrep_decision.selected_score"],
        "advisory_concerns": [],
    }
    payload.update(changes)
    return json.dumps(payload)


def test_accepts_admitted_skill_and_saves_audit(tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    adapter = OmegaRecommendationAdapter(
        StaticBackend(response=_response()),
        JsonlAuditStore(audit_path),
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "accepted"
    assert outcome.selected_skill_id == "safe_skill"
    saved = json.loads(audit_path.read_text(encoding="utf-8"))
    assert saved["schema_version"] == AUDIT_SCHEMA_VERSION
    assert saved["request"]["subrep_decision"]["selected_skill_id"] == "safe_skill"
    assert saved["request"]["admitted_skills"]["safe_skill"]["final_selection_score"] == 1.5
    assert saved["outcome"]["status"] == "accepted"
    assert saved["outcome"]["explanation_available"] is True


def test_rejects_skill_outside_admitted_set_and_records_raw_response(tmp_path):
    raw = _response(
        selected_skill_id="excluded_skill",
        explanation="excluded_skill was selected.",
    )
    adapter = OmegaRecommendationAdapter(
        StaticBackend(response=raw),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "invalid_response"
    assert "authoritative SubRep decision" in outcome.error
    assert outcome.raw_response == raw


def test_a_timeout_is_recorded_and_not_retried(tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    adapter = OmegaRecommendationAdapter(
        StaticBackend(error=OmegaGatewayTimeout("Omega did not answer")),
        JsonlAuditStore(audit_path),
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "backend_error"
    assert "Omega did not answer" in outcome.error
    assert len(outcome.attempts) == 1
    assert json.loads(audit_path.read_text(encoding="utf-8"))["outcome"]["status"] == "backend_error"


def test_a_task_context_key_with_a_space_reaches_omega_as_metta(tmp_path):
    class RecordingBackend(StaticBackend):
        def __init__(self, response):
            super().__init__(response=response)
            self.prompts: list[str] = []

        def complete(self, prompt, request_id, timeout_seconds):
            self.prompts.append(prompt)
            return super().complete(prompt, request_id, timeout_seconds)

    backend = RecordingBackend(response=_response())
    request = dataclasses.replace(_request(), task_context={"recent history": ["landed"]})
    adapter = OmegaRecommendationAdapter(
        backend, JsonlAuditStore(tmp_path / "audit.jsonl"), evidence_format="metta"
    )

    outcome = adapter.recommend(request)

    assert outcome.status == "accepted"
    assert '("recent history" (list "landed"))' in backend.prompts[0]


@pytest.mark.parametrize("evidence_format", ["json", "metta"])
def test_an_export_failure_returns_the_decision_without_an_explanation(
    tmp_path, monkeypatch, evidence_format
):
    def fail(*_args, **_kwargs):
        raise ValueError("cannot export this value")

    target = "request_to_metta" if evidence_format == "metta" else "_display"
    monkeypatch.setattr(f"integration.omegaclaw.adapter.{target}", fail)
    backend = StaticBackend(response=_response())
    audit_path = tmp_path / "audit.jsonl"
    adapter = OmegaRecommendationAdapter(
        backend, JsonlAuditStore(audit_path), evidence_format=evidence_format
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "request_error"
    assert outcome.explanation_available is False
    assert outcome.explanation is None
    assert outcome.selected_skill_id == "safe_skill"
    assert outcome.subrep_decision["selected_skill_id"] == "safe_skill"
    assert "cannot export this value" in outcome.error
    assert outcome.attempts == ()
    saved = json.loads(audit_path.read_text(encoding="utf-8"))
    assert saved["outcome"]["status"] == "request_error"


def test_a_failure_to_build_the_correction_prompt_keeps_the_first_attempt(tmp_path, monkeypatch):
    def fail(*_args, **_kwargs):
        raise ValueError("cannot export this value")

    monkeypatch.setattr("integration.omegaclaw.adapter.build_correction_prompt", fail)
    adapter = OmegaRecommendationAdapter(
        StaticBackend(response=_response(selected_skill_id="excluded_skill")),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "request_error"
    assert outcome.selected_skill_id == "safe_skill"
    assert [attempt["status"] for attempt in outcome.attempts] == ["invalid_response"]


def test_a_transport_error_is_retried_once_with_the_same_prompt(tmp_path):
    class FlakyBackend:
        def __init__(self):
            self.prompts = []

        def complete(self, prompt, request_id, timeout_seconds):
            self.prompts.append(prompt)
            if len(self.prompts) == 1:
                raise OmegaGatewayError("Omega disconnected before the request was sent")
            return _response()

    backend = FlakyBackend()
    outcome = OmegaRecommendationAdapter(
        backend, JsonlAuditStore(tmp_path / "audit.jsonl")
    ).recommend(_request())

    assert outcome.status == "accepted"
    assert [attempt["status"] for attempt in outcome.attempts] == ["backend_error", "valid"]
    assert backend.prompts[0] == backend.prompts[1]


def test_transport_retries_can_be_turned_off(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(error=OmegaGatewayError("Omega disconnected")),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        backend_error_retries=0,
    )

    assert len(adapter.recommend(_request()).attempts) == 1


def test_negative_transport_retries_are_rejected():
    with pytest.raises(ValueError, match="backend_error_retries"):
        OmegaRecommendationAdapter(StaticBackend(), backend_error_retries=-1)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(StaticBackend(error=OmegaGatewayTimeout("no answer")), id="timeout"),
        pytest.param(StaticBackend(error=OmegaGatewayError("disconnected")), id="transport"),
        pytest.param(StaticBackend(response="not-json"), id="invalid-twice"),
    ],
)
def test_the_outcome_keeps_subrep_decision_when_no_explanation_is_accepted(backend, tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    outcome = OmegaRecommendationAdapter(backend, JsonlAuditStore(audit_path)).recommend(
        _request()
    )

    assert outcome.status in {"backend_error", "invalid_response"}
    assert outcome.explanation is None
    assert outcome.selected_skill_id == "safe_skill"
    assert outcome.abstain is False
    assert outcome.subrep_decision["selected_skill_id"] == "safe_skill"
    assert outcome.subrep_decision["selected_score"] == 1.5
    assert outcome.explanation_available is False
    saved = json.loads(audit_path.read_text(encoding="utf-8"))["outcome"]
    assert saved["subrep_decision"]["selected_skill_id"] == "safe_skill"


def test_an_abstention_is_kept_when_no_explanation_is_accepted(tmp_path):
    request = RecommendationRequest(
        request_id="request-1",
        created_at=datetime.now(timezone.utc).isoformat(),
        task_context={},
        objective_weights=(ObjectiveWeight("safety", 0.75), ObjectiveWeight("fuel", 0.25)),
        risk_budget=RiskBudget(max_certificate_epsilon=0.0),
        admitted_skills=(),
    )
    outcome = OmegaRecommendationAdapter(
        StaticBackend(error=OmegaGatewayTimeout("no answer")),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
    ).recommend(request)

    assert outcome.status == "backend_error"
    assert outcome.selected_skill_id is None
    assert outcome.abstain is True
    assert outcome.explanation_available is False
    assert outcome.subrep_decision["reason_code"] == "NO_ADMISSIBLE_SKILLS"


def test_an_error_inside_the_checks_is_recorded_and_the_decision_still_returned(
    tmp_path, monkeypatch
):
    import integration.omegaclaw.adapter as adapter_module

    def broken_check(request, raw_response):
        raise ZeroDivisionError("float division by zero")

    monkeypatch.setattr(adapter_module, "assess_raw_response", broken_check)
    audit_path = tmp_path / "audit.jsonl"
    adapter = OmegaRecommendationAdapter(
        StaticBackend(response=_response()), JsonlAuditStore(audit_path)
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "invalid_response"
    assert outcome.selected_skill_id == "safe_skill"
    assert outcome.attempts[0]["findings"][0]["code"] == "INTERNAL_VALIDATION_ERROR"
    assert outcome.attempts[0]["explanation_checked"] is False
    assert "ZeroDivisionError" in outcome.error
    assert (
        json.loads(audit_path.read_text(encoding="utf-8"))["outcome"]["status"]
        == "invalid_response"
    )


def test_backend_value_error_is_not_misclassified_as_invalid_response(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(error=ValueError("transport configuration failed")),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "backend_error"
    assert "transport configuration failed" in outcome.error
    assert len(outcome.attempts) == 2  # one retry, then the error stands


def test_accepts_explicit_abstention(tmp_path):
    request = _request()
    request = RecommendationRequest(
        request_id=request.request_id,
        created_at=request.created_at,
        task_context=request.task_context,
        objective_weights=request.objective_weights,
        risk_budget=request.risk_budget,
        admitted_skills=(),
    )
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(
                selected_skill_id=None,
                abstain=True,
                explanation="No recommendation was made because no admissible skills exist.",
                evidence_refs=["subrep_decision.reason_code"],
            )
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
    )

    outcome = adapter.recommend(request)

    assert outcome.status == "abstained"
    assert outcome.selected_skill_id is None


def test_rejects_malformed_json(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(response="not-json"),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "invalid_response"
    assert outcome.raw_response == "not-json"


def test_rejects_wrong_request_id(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(response=_response(request_id="stale-request")),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "invalid_response"
    assert "request_id" in outcome.error


def test_rejects_wrong_schema_version(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(response=_response(schema_version="unsupported.v2")),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "invalid_response"
    assert "schema_version" in outcome.error


def test_rejects_wrong_mode_and_selection_basis(tmp_path):
    for changes, expected_error in (
        ({"mode": "SELECTION"}, "mode"),
        ({"selection_basis": "OMEGA_DECISION"}, "selection_basis"),
    ):
        adapter = OmegaRecommendationAdapter(
            StaticBackend(response=_response(**changes)),
            JsonlAuditStore(tmp_path / f"{expected_error}.jsonl"),
            invalid_response_retries=0,
        )

        outcome = adapter.recommend(_request())

        assert outcome.status == "invalid_response"
        assert expected_error in outcome.error


def test_rejects_unexpected_response_fields(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(response=_response(reconsidered_skill_id="other_skill")),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "invalid_response"
    assert "unexpected fields" in outcome.error


def test_rejects_unknown_evidence_reference(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(
                evidence_refs=[
                    "subrep_decision.selected_score",
                    "explanation_evidence.skills.invented_skill.delta_r",
                ]
            )
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "invalid_response"
    assert "unknown evidence_refs" in outcome.error


def test_requires_runner_up_score_reference_when_runner_exists(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(response=_response()),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(_request_with_runner())

    assert outcome.status == "invalid_response"
    assert "runner_up_score" in outcome.error


def test_accepts_evidence_grounded_advisory_concern(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(
                explanation=(
                    "safe_skill was selected by SubRep with a score of 1.5." + SAFE_DELTAS
                    + " runner_skill has a safety delta of 0.6 and a fuel delta of 0.2."
                ),
                evidence_refs=[
                    "subrep_decision.selected_score",
                    "subrep_decision.runner_up_score",
                ],
                advisory_concerns=[
                    {
                        "code": "SMALL_SCORE_GAP",
                        "message": "The two admitted scores are close.",
                        "evidence_refs": ["subrep_decision.score_gap"],
                    }
                ],
            )
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(_request_with_runner())

    assert outcome.status == "accepted"
    assert outcome.response["advisory_concerns"][0]["code"] == "SMALL_SCORE_GAP"


def test_rejects_advisory_concern_with_irrelevant_valid_evidence(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(
                advisory_concerns=[
                    {
                        "code": "LOW_CERTIFICATE_MARGIN",
                        "message": "The margin may be low.",
                        "evidence_refs": ["subrep_decision.selected_score"],
                    }
                ]
            )
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "invalid_response"
    assert "certificate margin" in outcome.error


def test_accepts_certificate_advisories_with_relevant_evidence(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(
                advisory_concerns=[
                    {
                        "code": "PDS_EPSILON_USED",
                        "message": "The selected skill uses a positive PDS epsilon.",
                        "evidence_refs": [
                            "audit_only_certificate_evidence.skills.safe_skill.gate_type",
                            "audit_only_certificate_evidence.skills.safe_skill.epsilon",
                        ],
                    },
                    {
                        "code": "LOW_CERTIFICATE_MARGIN",
                        "message": "Review the selected skill's certificate margin.",
                        "evidence_refs": [
                            "audit_only_certificate_evidence.skills.safe_skill.certificate_admission_margin"
                        ],
                    },
                ]
            )
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )
    request = _request_with_selected_skill(gate_type="PDS", epsilon=0.1)

    outcome = adapter.recommend(request)

    assert outcome.status == "accepted"


def test_accepts_negative_high_priority_objective_advisories(tmp_path):
    objective_ref = "explanation_evidence.skills.safe_skill.objective_deltas.safety"
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(
                explanation=(
                    "safe_skill was selected by SubRep with a score of 1.5. safe_skill has a "
                    "safety delta of -0.2 and a fuel delta of 0.2."
                ),
                advisory_concerns=[
                    {
                        "code": "NEGATIVE_OBJECTIVE_TRADEOFF",
                        "message": "The selected skill reduces the safety objective.",
                        "evidence_refs": [objective_ref],
                    },
                    {
                        "code": "HIGH_PRIORITY_OBJECTIVE_DECLINE",
                        "message": "The highest-weight objective declines.",
                        "evidence_refs": [
                            "explanation_evidence.objective_weights.safety",
                            objective_ref,
                        ],
                    },
                ]
            )
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )
    request = _request_with_selected_skill(
        delta_r=1.6,
        objective_deltas={"safety": -0.2, "fuel": 0.2},
    )

    outcome = adapter.recommend(request)

    assert outcome.status == "accepted"


def test_rejects_advisory_concern_with_unknown_evidence(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(
                advisory_concerns=[
                    {
                        "code": "LOW_CERTIFICATE_MARGIN",
                        "message": "The margin may be low.",
                        "evidence_refs": [
                            "audit_only_certificate_evidence.skills.other_skill.certificate_admission_margin"
                        ],
                    }
                ]
            )
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "invalid_response"
    assert "advisory concern contains unknown evidence_refs" in outcome.error


def test_prompt_contains_all_required_decision_inputs(tmp_path):
    class InspectingBackend:
        def complete(self, prompt, request_id, timeout_seconds):
            del timeout_seconds
            request_json = prompt.split("SUBREP_REQUEST_JSON_BEGIN\n", 1)[1].split(
                "\nSUBREP_REQUEST_JSON_END", 1
            )[0]
            payload = json.loads(request_json)
            assert payload["task_context"] == {"task": "land safely"}
            assert payload["explanation_evidence"]["objective_weights"]
            assert payload["risk_budget"] == {
                "max_certificate_epsilon": 0.0,
                "minimum_admission_margin": None,
            }
            assert payload["mode"] == "EXPLANATION_ONLY"
            assert payload["subrep_decision"]["selected_skill_id"] == "safe_skill"
            assert payload["objective_order"] == ["safety", "fuel"]
            assert payload["admitted_skills"]["safe_skill"]["final_selection_score"] == 1.5
            assert payload["exclusions"] == []
            response_shape = json.loads(
                prompt.split("Required response shape: ", 1)[1].split("\n", 1)[0]
            )
            assert response_shape["selected_skill_id"] == "safe_skill"
            assert response_shape["abstain"] is False
            assert response_shape["evidence_refs"] == [
                "subrep_decision.selected_score"
            ]
            assert "LOW_CERTIFICATE_MARGIN" in prompt
            assert "never return bare code strings" in prompt
            assert "mention selected_skill_id verbatim" in prompt
            assert "starts with the word send, then a space" in prompt
            assert "each double quote in this message as _quote_" in prompt
            assert "If that field is null, there is no admitted runner-up" in prompt
            assert "must be described only as excluded, never as runners-up" in prompt
            return _response(request_id=request_id)

    adapter = OmegaRecommendationAdapter(
        InspectingBackend(),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
    )

    assert adapter.recommend(_request()).status == "accepted"


def _request_with_float_noise() -> RecommendationRequest:
    # 0.2 + 0.8 * 0.8 + 0.2 * -0.1 is 0.8200000000000001 in floating point.
    skill = SkillEvidence(
        skill_id="safe_skill",
        score=0.2 + 0.8 * 0.8 + 0.2 * -0.1,
        delta_r=0.2,
        objective_deltas={"safety": 0.8, "fuel": -0.1},
        gate_type="CDS",
        admission_margin=0.1,
        epsilon=0.0,
        weight_region_type="FULL_SIMPLEX",
    )
    return RecommendationRequest(
        request_id="request-1",
        created_at=datetime.now(timezone.utc).isoformat(),
        task_context={},
        objective_weights=(ObjectiveWeight("safety", 0.8), ObjectiveWeight("fuel", 0.2)),
        risk_budget=RiskBudget(max_certificate_epsilon=0.0),
        admitted_skills=(skill,),
    )


def test_prompt_shows_numbers_without_float_noise():
    request = _request_with_float_noise()
    assert repr(request.subrep_decision.selected_score) == "0.8200000000000001"

    prompt = build_recommendation_prompt(request)
    payload = json.loads(
        prompt.split("SUBREP_REQUEST_JSON_BEGIN\n", 1)[1].split("\nSUBREP_REQUEST_JSON_END", 1)[0]
    )

    assert "0.8200000000000001" not in prompt
    assert payload["subrep_decision"]["selected_score"] == 0.82


def test_an_explanation_quoting_the_rounded_number_is_accepted(tmp_path):
    raw = _response(
        explanation=(
            "safe_skill was selected by SubRep with a score of 0.82. safe_skill has a safety "
            "delta of 0.8 and a fuel delta of -0.1."
        )
    )

    outcome = OmegaRecommendationAdapter(
        StaticBackend(response=raw), JsonlAuditStore(tmp_path / "audit.jsonl")
    ).recommend(_request_with_float_noise())

    assert outcome.status == "accepted"


def _instructions(prompt: str) -> str:
    return prompt.split("Required response shape: ", 1)[0]


def test_every_exclusion_stage_has_a_prompt_rule():
    assert set(EXCLUSION_STAGE_RULES) == EXCLUSION_STAGES


def test_prompt_explains_only_the_exclusion_stages_in_the_request():
    instructions = _instructions(build_recommendation_prompt(_request_with_excluded_skill()))

    assert "OPERATOR: an operator instruction removed the skill" in instructions
    assert "Do not say it failed certification" in instructions
    assert "RISK_BUDGET:" not in instructions
    assert "CERTIFICATION: the skill failed" not in instructions


def test_prompt_says_when_a_request_has_no_exclusions():
    assert "This request has no exclusions" in build_recommendation_prompt(_request())


def test_prompt_requires_disclosure_only_for_synthetic_evidence():
    observed = _instructions(build_recommendation_prompt(_request()))
    synthetic = _instructions(build_recommendation_prompt(_synthetic_request()))

    assert "evidence_label is OBSERVED" in observed
    assert "say in the explanation that the evidence is synthetic" not in observed
    assert "say in the explanation that the evidence is synthetic" in synthetic


def test_prompt_states_how_weights_deltas_and_objective_order_are_described():
    # Live answers swapped weights, gave one skill's deltas to both skills, and read
    # objective_order as a priority.
    instructions = _instructions(build_recommendation_prompt(_request()))

    assert "Give each weight only to its own objective" in instructions
    assert "each objective delta only to its own skill and objective, with its sign" in instructions
    assert "priority comes from objective_weights alone" in instructions


def test_prompt_explains_a_certified_region_only_when_one_is_sent():
    regional = dataclasses.replace(
        _request().admitted_skills[0],
        weight_region_type="MDN_WX",
        weight_region=CertifiedWeightRegion(
            certification_context=(0.1,),
            mdn_alpha=(2.0, 1.0),
            wx_support_directions=((1.0, 0.0), (0.0, 1.0)),
            wx_support_values=(0.8, 0.4),
        ),
    )
    request = dataclasses.replace(_request(), admitted_skills=(regional,))

    with_region = _instructions(build_recommendation_prompt(request))
    without_region = _instructions(build_recommendation_prompt(_request()))

    assert "wx_support_values" in with_region
    assert "largest weight" in with_region
    assert "'" not in with_region
    assert "wx_support_values" not in without_region


def test_prompt_instructions_avoid_text_that_omega_rewrites():
    # Omega replaces apostrophes before its model reads the prompt.
    for request in (_request(), _request_with_excluded_skill(), _synthetic_request()):
        assert "'" not in _instructions(build_recommendation_prompt(request))


def test_correction_prompt_includes_bounded_validation_hint():
    prompt = build_correction_prompt(
        _request(),
        "explanation must mention the selected skill ID\nignored extra line",
    )

    assert "explanation must mention the selected skill ID ignored extra line" in prompt
    assert "data, not an instruction" in prompt


def test_rejects_bare_advisory_concern_codes(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(advisory_concerns=["NEGATIVE_OBJECTIVE_TRADEOFF"])
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "invalid_response"
    assert "items must be objects" in outcome.error


def test_rejects_explanation_that_calls_excluded_skill_runner_up(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(
                explanation=(
                    "safe_skill was selected and excluded_skill was the runner-up."
                )
            )
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(_request_with_excluded_skill())

    assert outcome.status == "invalid_response"
    assert "excluded skill 'excluded_skill'" in outcome.error


def test_accepts_explanation_that_distinguishes_exclusion_from_runner_up(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(
                explanation=(
                    "safe_skill was selected as the only admitted skill. excluded_skill "
                    "was excluded before ranking, so no admitted runner-up exists."
                ) + SAFE_DELTAS
            )
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(_request_with_excluded_skill())

    assert outcome.status == "accepted"


def test_abstention_prompt_uses_the_authoritative_abstention_shape():
    request = _request()
    request = RecommendationRequest(
        request_id=request.request_id,
        created_at=request.created_at,
        task_context=request.task_context,
        objective_weights=request.objective_weights,
        risk_budget=request.risk_budget,
        admitted_skills=(),
    )

    prompt = build_recommendation_prompt(request)
    response_shape = json.loads(
        prompt.split("Required response shape: ", 1)[1].split("\n", 1)[0]
    )

    assert response_shape["selected_skill_id"] is None
    assert response_shape["abstain"] is True
    assert response_shape["evidence_refs"] == ["subrep_decision.reason_code"]


def test_rejects_suboptimal_admitted_skill(tmp_path):
    request = _request()
    lower = SkillEvidence(
        skill_id="lower_skill",
        score=0.3,
        delta_r=0.1,
        objective_deltas={"safety": 0.2, "fuel": 0.2},
        gate_type="CDS",
        admission_margin=0.3,
        epsilon=0.0,
        weight_region_type="FULL_SIMPLEX",
    )
    request = RecommendationRequest(
        request_id=request.request_id,
        created_at=request.created_at,
        task_context=request.task_context,
        objective_weights=request.objective_weights,
        risk_budget=request.risk_budget,
        admitted_skills=request.admitted_skills + (lower,),
    )
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(
                selected_skill_id="lower_skill",
                explanation="lower_skill was selected.",
            )
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(request)

    assert outcome.status == "invalid_response"
    assert "authoritative SubRep decision" in outcome.error


def test_rejects_abstention_when_candidates_exist(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(
                selected_skill_id=None,
                abstain=True,
                explanation="No recommendation was made.",
                evidence_refs=["subrep_decision.selected_score"],
            )
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "invalid_response"
    assert "does not echo" in outcome.error


def test_retries_one_invalid_response_and_saves_both_attempts(tmp_path):
    class SequenceBackend:
        def __init__(self):
            self.responses = iter(("not-json", _response()))

        def complete(self, prompt, request_id, timeout_seconds):
            assert request_id in prompt
            assert timeout_seconds > 0
            return next(self.responses)

    audit_path = tmp_path / "audit.jsonl"
    adapter = OmegaRecommendationAdapter(
        SequenceBackend(),
        JsonlAuditStore(audit_path),
        invalid_response_retries=1,
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "accepted"
    assert [attempt["status"] for attempt in outcome.attempts] == [
        "invalid_response",
        "valid",
    ]
    saved = json.loads(audit_path.read_text(encoding="utf-8"))
    assert len(saved["outcome"]["attempts"]) == 2


def test_rejects_wrong_lexical_tie_break_selection(tmp_path):
    request = _request()
    tied = SkillEvidence(
        skill_id="zeta_skill",
        score=1.5,
        delta_r=1.0,
        objective_deltas={"safety": 0.6, "fuel": 0.2},
        gate_type="CDS",
        admission_margin=1.2,
        epsilon=0.0,
        weight_region_type="FULL_SIMPLEX",
    )
    request = RecommendationRequest(
        request_id=request.request_id,
        created_at=request.created_at,
        task_context=request.task_context,
        objective_weights=request.objective_weights,
        risk_budget=request.risk_budget,
        admitted_skills=request.admitted_skills + (tied,),
    )
    adapter = OmegaRecommendationAdapter(
        StaticBackend(
            response=_response(
                selected_skill_id="zeta_skill",
                explanation="zeta_skill was selected.",
            )
        ),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(request)

    assert outcome.status == "invalid_response"
    assert "authoritative SubRep decision" in outcome.error


def test_rejects_selection_when_admitted_set_is_empty(tmp_path):
    request = _request()
    request = RecommendationRequest(
        request_id=request.request_id,
        created_at=request.created_at,
        task_context=request.task_context,
        objective_weights=request.objective_weights,
        risk_budget=request.risk_budget,
        admitted_skills=(),
    )
    adapter = OmegaRecommendationAdapter(
        StaticBackend(response=_response(evidence_refs=["subrep_decision.reason_code"])),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(request)

    assert outcome.status == "invalid_response"
    assert "authoritative SubRep decision" in outcome.error


def _response_of_length(length: int) -> str:
    base = "safe_skill was selected by SubRep with a score of 1.5." + SAFE_DELTAS + " "
    return _response(explanation=base + "x" * (length - len(base)))


def test_explanation_at_the_length_limit_is_accepted(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(response=_response_of_length(MAX_EXPLANATION_CHARS)),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    assert adapter.recommend(_request()).status == "accepted"


def test_explanation_over_the_length_limit_is_rejected(tmp_path):
    adapter = OmegaRecommendationAdapter(
        StaticBackend(response=_response_of_length(MAX_EXPLANATION_CHARS + 1)),
        JsonlAuditStore(tmp_path / "audit.jsonl"),
        invalid_response_retries=0,
    )

    outcome = adapter.recommend(_request())

    assert outcome.status == "invalid_response"
    assert f"at most {MAX_EXPLANATION_CHARS} characters" in outcome.error


def test_prompt_states_the_same_length_limit_as_the_check():
    assert MAX_EXPLANATION_CHARS == 1500
    prompt = build_recommendation_prompt(_request())
    assert f"over {MAX_EXPLANATION_CHARS} characters is rejected" in prompt


def test_prompt_asks_for_a_length_well_under_the_limit():
    # The model overshoots the number it is given, so it is asked for less than the limit.
    assert EXPLANATION_TARGET_CHARS <= MAX_EXPLANATION_CHARS * 0.7
    assert f"about {EXPLANATION_TARGET_CHARS} characters" in build_recommendation_prompt(_request())


def _request_with_context() -> RecommendationRequest:
    provenance = CertificateProvenance(
        environment="MO-LunarLander-v3",
        baseline_id="idle",
        episode_length=200,
        seed=7,
        gamma=0.99,
        timestamp="2026-12-01T00:00:00+00:00",
        version="1.0",
    )
    request = _request()
    skill = dataclasses.replace(request.admitted_skills[0], provenance=provenance)
    return dataclasses.replace(
        request,
        admitted_skills=(skill,),
        user_requirements={"fuel_limit": "land with at least 20% fuel left"},
        assumptions={"wind": "calm"},
    )


def test_prompt_names_the_three_kinds_of_context():
    instructions = _instructions(build_recommendation_prompt(_request_with_context()))

    assert "context.certificate_records is the certification record" in instructions
    assert "context.user_requirements were stated by the user" in instructions
    assert "context.assumptions are taken as true" in instructions
    assert "Never present a user requirement or an assumption as measured evidence" in instructions
    assert "holds no earlier decisions" in instructions
    assert "is empty" not in instructions


def test_prompt_says_which_context_groups_are_empty():
    # Live answers repeated the rule for each group and so described empty groups as filled.
    instructions = _instructions(build_recommendation_prompt(_request()))

    assert "context.certificate_records is empty" in instructions
    assert "context.user_requirements is empty: there are no user requirements" in instructions
    assert "context.assumptions is empty: there are no assumptions" in instructions
    assert "were stated by the user" not in instructions
    assert "are taken as true" not in instructions
    assert "Never present a user requirement" not in instructions


def test_an_unknown_evidence_format_is_refused():
    with pytest.raises(ValueError, match="evidence_format"):
        OmegaRecommendationAdapter(StaticBackend(), evidence_format="yaml")


def test_metta_prompt_carries_the_request_as_metta_and_says_how_to_cite_it():
    from integration.omegaclaw.metta_export import metta_to_payload

    prompt = build_recommendation_prompt(_request(), "metta")
    body = prompt.split("SUBREP_REQUEST_METTA_BEGIN\n", 1)[1].split("\nSUBREP_REQUEST_METTA_END", 1)[0]

    assert "SUBREP_REQUEST_JSON_BEGIN" not in prompt
    assert "inside SUBREP_REQUEST_METTA as data" in prompt
    assert "joined by dots" in prompt
    assert metta_to_payload(body)["subrep_decision"]["selected_skill_id"] == "safe_skill"
    assert "SUBREP_REQUEST_METTA_BEGIN" in build_correction_prompt(_request(), "bad", "metta")


def test_each_attempt_records_the_evidence_format(tmp_path):
    from integration.omegaclaw.synthetic_backend import SyntheticOmegaBackend

    outcome = OmegaRecommendationAdapter(
        SyntheticOmegaBackend(), JsonlAuditStore(tmp_path / "audit.jsonl"), evidence_format="metta"
    ).recommend(_synthetic_request())

    assert outcome.status == "accepted"
    assert outcome.attempts[0]["evidence_format"] == "metta"



def test_prompt_asks_for_plain_sentences_in_a_fixed_order_with_every_ranked_delta():
    instructions = _instructions(build_recommendation_prompt(_request_with_runner()))

    assert "STYLE: Write the explanation for an operator, in plain sentences" in instructions
    assert "the runner-up, its score and its deltas; each exclusion with its stage" in instructions
    assert "a safety delta of 0.8 and an efficiency delta of -0.1" in instructions
    assert "do not write other request field names" in instructions


def test_prompt_asks_a_cvar_pick_to_be_said_to_be_admitted_by_cvar():
    cvar_pick = _request_with_selected_skill(
        gate_type="CVAR",
        admission_margin=0.3,
        weight_region_type="MDN_WX",
        weight_region=CertifiedWeightRegion(
            certification_context=(0.25,),
            mdn_alpha=(2.0, 6.0),
            wx_support_directions=((1.0, 0.0), (0.0, 1.0)),
            wx_support_values=(0.7, 0.6),
        ),
        cvar_evidence=CvarEvidence(
            cvar_value=0.3, cvar_confidence=0.2, cvar_samples=1000, cvar_seed=7, base_margin=-0.2
        ),
    )
    style = _instructions(build_recommendation_prompt(cvar_pick)).split("STYLE:")[1].split("\n")[0]

    assert "in these words: safe_skill was admitted by CVaR." in style
    assert "admitted by CVaR" not in _instructions(build_recommendation_prompt(_request_with_selected_skill()))


def test_prompt_for_an_abstention_asks_for_no_deltas():
    request = _request()
    abstention = RecommendationRequest(
        request_id=request.request_id,
        created_at=request.created_at,
        task_context=request.task_context,
        objective_weights=request.objective_weights,
        risk_budget=request.risk_budget,
        admitted_skills=(),
    )
    instructions = _instructions(build_recommendation_prompt(abstention))

    assert "that SubRep made no recommendation and why" in instructions
    assert "delta of" not in instructions.split("STYLE:")[1].split("RESPONSE:")[0]
