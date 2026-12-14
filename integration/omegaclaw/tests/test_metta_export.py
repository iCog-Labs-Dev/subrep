from __future__ import annotations

import dataclasses

import pytest

from integration.omegaclaw.contracts import CertifiedWeightRegion
from integration.omegaclaw.metta_export import ROOT_SYMBOL, metta_to_payload, request_to_metta
from integration.omegaclaw.scenarios import predefined_scenarios
from integration.omegaclaw.service import SubRepOmegaRecommendationService


def _requests():
    service = SubRepOmegaRecommendationService(adapter=None)
    return [
        pytest.param(
            service.build_request_from_library(
                **scenario.service_arguments(), evidence_label="SYNTHETIC", request_id="metta"
            ),
            id=scenario.name,
        )
        for scenario in predefined_scenarios()
    ]


@pytest.mark.parametrize("request_", _requests())
def test_metta_carries_exactly_what_the_json_carries(request_):
    payload = request_.to_dict()

    assert metta_to_payload(request_to_metta(payload)) == payload


@pytest.mark.parametrize("request_", _requests())
def test_metta_keeps_the_facts_an_explanation_rests_on(request_):
    payload = request_.to_dict()
    back = metta_to_payload(request_to_metta(payload))

    assert back["subrep_decision"] == payload["subrep_decision"]
    assert back["objective_order"] == payload["objective_order"]
    assert list(back["admitted_skills"]) == list(payload["admitted_skills"])
    for skill_id, skill in payload["admitted_skills"].items():
        assert back["admitted_skills"][skill_id]["final_selection_score"] == skill["final_selection_score"]
    assert back["audit_only_certificate_evidence"] == payload["audit_only_certificate_evidence"]
    assert [item["stage"] for item in back["exclusions"]] == [item["stage"] for item in payload["exclusions"]]
    assert back["certified_alternatives"] == payload["certified_alternatives"]
    assert back["context"] == payload["context"]


def test_metta_carries_the_region_of_a_regional_certificate():
    request = _requests()[0].values[0]
    selected, *others = request.admitted_skills
    regional = dataclasses.replace(
        selected,
        weight_region_type="MDN_WX",
        weight_region=CertifiedWeightRegion(
            certification_context=(0.25, -1.5),
            mdn_alpha=(2.0, 6.0),
            wx_support_directions=((1.0, 0.0), (0.0, 1.0)),
            wx_support_values=(0.7, 0.6),
        ),
    )
    payload = dataclasses.replace(request, admitted_skills=(regional, *others)).to_dict()

    text = request_to_metta(payload)
    back = metta_to_payload(text)

    assert back == payload
    assert "(wx_support_values (list 0.7 0.6))" in text
    assert "(certification_context (list 0.25 -1.5))" in text


def test_metta_text_names_each_top_level_field():
    payload = {"subrep_decision": {"selected_skill_id": "skill_safety", "abstain": False}}

    text = request_to_metta(payload)

    assert text.startswith(f"({ROOT_SYMBOL}")
    assert '(subrep_decision (selected_skill_id "skill_safety") (abstain False))' in text


@pytest.mark.parametrize(
    "value",
    [
        pytest.param([], id="empty-list"),
        pytest.param({}, id="empty-mapping"),
        pytest.param(None, id="null"),
        pytest.param(True, id="bool"),
        pytest.param(1, id="int"),
        pytest.param(1.0, id="float-that-looks-like-int"),
        pytest.param(-0.1, id="negative-float"),
        pytest.param(1e-12, id="exponent"),
        pytest.param('say "hi" \\ then\nstop', id="escaped-string"),
        pytest.param([{"a": 1}, [2, 3], "x"], id="records-and-nested-lists"),
    ],
)
def test_every_kind_of_value_survives_the_round_trip(value):
    payload = {"field": value}

    back = metta_to_payload(request_to_metta(payload))

    assert back == payload
    assert type(back["field"]) is type(value)


@pytest.mark.parametrize(
    "key", ["recent history", "a.b", "list", "record", "Nil", "1st", "", 'say "hi"', "café"]
)
def test_any_json_key_survives_the_round_trip(key):
    payload = {"task_context": {key: {key: [{key: 1}]}}, key: "x"}

    assert metta_to_payload(request_to_metta(payload)) == payload


def test_a_plain_key_stays_a_symbol_and_another_key_is_quoted():
    text = request_to_metta({"task_context": {"recent history": 1, "recent_history": 2}})

    assert '("recent history" 1)' in text
    assert "(recent_history 2)" in text


@pytest.mark.parametrize("key", [1, None, ("a",)])
def test_a_key_that_is_not_a_string_is_refused(key):
    with pytest.raises(ValueError, match="cannot be a MeTTa field name"):
        request_to_metta({"task_context": {key: 1}})


@pytest.mark.parametrize(
    "text",
    ["(other-root (a 1))", f"({ROOT_SYMBOL} (a 1)", f"({ROOT_SYMBOL} (a 1)) extra", f"({ROOT_SYMBOL} (a 1) (a 2))"],
)
def test_text_that_is_not_one_request_is_refused(text):
    with pytest.raises(ValueError):
        metta_to_payload(text)


def test_hyperon_reads_the_export_as_one_expression():
    hyperon = pytest.importorskip("hyperon")
    request = _requests()[-1].values[0]

    payload = request.to_dict()
    payload["task_context"] = {**payload["task_context"], "recent history": [1, 2]}
    atoms = hyperon.MeTTa().parse_all(request_to_metta(payload))

    assert len(atoms) == 1
    assert str(atoms[0].get_children()[0]) == ROOT_SYMBOL
