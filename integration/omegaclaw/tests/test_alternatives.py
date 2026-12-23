from __future__ import annotations

import pytest

from integration.omegaclaw.adapter import build_recommendation_prompt
from integration.omegaclaw.alternatives import ABOVE, BELOW, SkillTerms, alternative_conditions
from integration.omegaclaw.scenarios import predefined_scenarios
from integration.omegaclaw.service import SubRepOmegaRecommendationService


def _terms(skill_id, delta_r, deltas, region="FULL_SIMPLEX") -> SkillTerms:
    return SkillTerms(skill_id, delta_r, deltas, region)


def _score(terms: SkillTerms, weights) -> float:
    return terms.delta_r + sum(weights[name] * terms.objective_deltas[name] for name in weights)


def _scenario_request(name: str):
    scenario = next(item for item in predefined_scenarios() if item.name == name)
    return SubRepOmegaRecommendationService(adapter=None).build_request_from_library(
        **scenario.service_arguments(), evidence_label="SYNTHETIC", request_id="alternatives"
    )


SAFETY = _terms("skill_safety", 0.2, {"safety": 0.8, "efficiency": -0.1})
EFFICIENCY = _terms("skill_efficiency", 0.2, {"safety": -0.1, "efficiency": 0.8})
CLOSE_WEIGHTS = {"safety": 0.55, "efficiency": 0.45}


def test_close_call_gives_the_weight_at_which_the_alternative_takes_over():
    conditions = alternative_conditions(CLOSE_WEIGHTS, SAFETY, [EFFICIENCY])["skill_efficiency"]
    by_objective = {item["objective_id"]: item for item in conditions}

    assert by_objective["efficiency"]["direction"] == ABOVE
    assert by_objective["efficiency"]["threshold_weight"] == pytest.approx(0.5, abs=1e-12)
    assert by_objective["efficiency"]["current_weight"] == 0.45
    assert by_objective["safety"]["direction"] == BELOW
    assert by_objective["safety"]["threshold_weight"] == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parametrize(
    "weights",
    [
        pytest.param(CLOSE_WEIGHTS, id="two-objectives"),
        pytest.param({"safety": 0.8, "efficiency": 0.2}, id="clear-lead"),
    ],
)
def test_scores_tie_at_the_threshold_and_cross_just_past_it(weights):
    for condition in alternative_conditions(weights, SAFETY, [EFFICIENCY])["skill_efficiency"]:
        at = condition["weights_at_threshold"]
        assert sum(at.values()) == pytest.approx(1.0, abs=1e-12)
        assert _score(EFFICIENCY, at) == pytest.approx(_score(SAFETY, at), abs=1e-9)
        step = 1e-6 if condition["direction"] == ABOVE else -1e-6
        objective = condition["objective_id"]
        past = condition["threshold_weight"] + step
        rest = 1.0 - weights[objective]
        moved = {
            name: past if name == objective else (1.0 - past) * weights[name] / rest
            for name in weights
        }
        assert _score(EFFICIENCY, moved) > _score(SAFETY, moved)


def test_three_objectives_keep_the_weights_on_the_simplex():
    weights = {"safety": 0.5, "efficiency": 0.3, "comfort": 0.2}
    selected = _terms("a", 0.1, {"safety": 0.9, "efficiency": 0.1, "comfort": 0.0})
    other = _terms("b", 0.1, {"safety": 0.1, "efficiency": 0.6, "comfort": 0.5})

    conditions = alternative_conditions(weights, selected, [other])["b"]

    assert conditions
    for condition in conditions:
        at = condition["weights_at_threshold"]
        assert sum(at.values()) == pytest.approx(1.0, abs=1e-12)
        assert all(0.0 <= value <= 1.0 for value in at.values())
        assert _score(other, at) == pytest.approx(_score(selected, at), abs=1e-9)


def test_an_alternative_that_never_catches_up_has_no_condition():
    behind = _terms("behind", 0.0, {"safety": 0.7, "efficiency": -0.2})

    assert alternative_conditions(CLOSE_WEIGHTS, SAFETY, [behind]) == {}


def test_a_constant_score_gap_has_no_turning_point():
    lower_reward = _terms("lower_reward", 0.1, dict(SAFETY.objective_deltas))

    assert alternative_conditions(CLOSE_WEIGHTS, SAFETY, [lower_reward]) == {}


def test_an_objective_holding_all_the_weight_is_not_moved():
    weights = {"safety": 1.0, "efficiency": 0.0}
    conditions = alternative_conditions(weights, SAFETY, [EFFICIENCY]).get("skill_efficiency", [])

    assert all(item["objective_id"] != "safety" for item in conditions)


@pytest.mark.parametrize(
    ("selected", "other"),
    [
        pytest.param(SAFETY, _terms("skill_efficiency", 0.2, EFFICIENCY.objective_deltas, "MDN_WX"), id="alternative-mdn"),
        pytest.param(_terms("skill_safety", 0.2, SAFETY.objective_deltas, "MDN_WX"), EFFICIENCY, id="selected-mdn"),
    ],
)
def test_a_certificate_for_part_of_the_simplex_gives_no_condition(selected, other):
    assert alternative_conditions(CLOSE_WEIGHTS, selected, [other]) == {}


def test_the_selected_skill_cannot_be_its_own_alternative():
    with pytest.raises(ValueError, match="is the selected skill"):
        alternative_conditions(CLOSE_WEIGHTS, SAFETY, [SAFETY])


def test_the_request_lists_conditions_without_changing_the_selection():
    request = _scenario_request("close_alternative")
    section = request.to_dict()["certified_alternatives"]

    assert request.subrep_decision.selected_skill_id == "skill_safety"
    assert section["compared_with"] == "skill_safety"
    assert set(section["skills"]) == {"skill_efficiency"}
    assert "certified_alternatives.skills.skill_efficiency.conditions.0.threshold_weight" in (
        request.valid_evidence_refs()
    )
    assert "ALTERNATIVES:" in build_recommendation_prompt(request)


@pytest.mark.parametrize(
    ("name", "excluded"),
    [
        pytest.param("excluded_skill", "skill_efficiency", id="operator"),
        pytest.param("risk_budget_exclusion", "skill_fast_pds", id="risk-budget"),
        pytest.param("runtime_inadmissible", "skill_regional", id="runtime"),
    ],
)
def test_an_excluded_skill_is_never_an_alternative(name, excluded):
    request = _scenario_request(name)

    assert excluded not in request.to_dict()["certified_alternatives"]["skills"]


def test_an_abstention_has_no_alternatives_and_the_prompt_says_so():
    request = _scenario_request("abstention_mixed_reasons")

    assert request.to_dict()["certified_alternatives"]["skills"] == {}
    prompt = build_recommendation_prompt(request)
    assert "certified_alternatives has no skills" in prompt
    assert "threshold_weight" not in prompt.split("SUBREP_REQUEST_JSON_BEGIN")[0]
