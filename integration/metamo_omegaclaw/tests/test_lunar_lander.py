"""SubRep's MO-LunarLander decisions as OmegaClaw explanation requests.

The mapping tests read recorded decisions from the final evaluation run
(tests/data/lunar_lander_steps.json) and fly nothing:

* held-out adaptive 5002: the weights changed the pick; five skills admitted.
* held-out adaptive 5032: MetaMo's budget admitted a skill only the PDS
  tolerance lets through.
* held-out adaptive 5034: an abstention; the landing skills failed the PDS gate.
* held-out adaptive 5008: an abstention; the task-failure guard rejected most
  candidates.
* held-out fixed 5002 and same-seed adaptive 5002: the fixed arm (no
  modulators) and a same-seed step (the flight seed is the decision seed).

The MDN-mode tests read recorded decisions from the comparison of the direct
mapping and the MDN mode (the same file's `mdn_arm_records`, written by
tests/data/extract_lunar_lander_mdn_steps.py):

* held-out mdn 300139: the pick was admitted by CVaR alone.
* held-out mdn 300000: a PDS pick with skills CVaR alone admitted beside it.
* held-out mdn 300045: an abstention.
* held-out mdn 300047: a skill PDS admitted over the MDN region whose margin
  over the full simplex is below the negative tolerance.
* held-out mdn_full_simplex and mdn_selection 300000: the other MDN arms.

The live tests fly a short MetaMo loop, in each mode, and need MetaMo.
"""

from __future__ import annotations

import copy
import functools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from integration.omegaclaw.adapter import OmegaRecommendationAdapter
from integration.omegaclaw.audit import JsonlAuditStore
from integration.omegaclaw.claims import explanation_findings
from integration.omegaclaw.contracts import MAX_EXPLANATION_CHARS, NO_ADMISSIBLE_SKILLS
from integration.metamo_omegaclaw import (
    LUNAR_LANDER_OBJECTIVES,
    REPLAY_ARMS,
    Candidate,
    CvarRecomputer,
    DecisionMismatch,
    GroupedSyntheticBackend,
    build_request,
    candidates_from_step,
    explain,
    replay_requests,
    task_context,
)
from integration.metamo_omegaclaw.__main__ import main as run_script
from integration.metamo_omegaclaw.requests import (
    GUARD_REASON,
    MDN_REGION_PDS_CVAR_REASON,
    PDS_CVAR_REASON,
    PDS_REASON,
)
from integration.omegaclaw.synthetic_backend import SyntheticOmegaBackend

FIXTURES = Path(__file__).with_name("data") / "lunar_lander_steps.json"
FIXTURE_DATA = json.loads(FIXTURES.read_text(encoding="utf-8"))
ARM_RECORDS = FIXTURE_DATA["arm_records"]
MDN_ARM_RECORDS = FIXTURE_DATA["mdn_arm_records"]
MDN_SOURCE = FIXTURE_DATA["mdn_source"]
HELD_OUT_OFFSET = 10000
# psi starts with the 8 values of the LunarLander observation (demo.run_lunar_lander_metamo.OBS_DIM).
OBSERVATION_SIZE = 8


def _record(mode: str, arm: str) -> dict:
    return next(r for r in ARM_RECORDS if r["mode"] == mode and r["arm"] == arm)


def _step(seed: int, mode: str = "held_out", arm: str = "adaptive") -> dict:
    return next(s for s in _record(mode, arm)["steps"] if s["seed"] == seed)


def _request(seed: int, mode: str = "held_out", arm: str = "adaptive"):
    record = _record(mode, arm)
    return replay_requests({**record, "steps": [_step(seed, mode, arm)]})[0].request


def _build(step: dict, **overrides):
    arguments = dict(
        objective_ids=LUNAR_LANDER_OBJECTIVES,
        weights=step["signal"]["weights"],
        tolerance=step["pds_tolerance"],
        candidates=candidates_from_step(step),
        selected_skill_id=step["selected"],
        task_context={"environment": "MO-LunarLander"},
        request_id="test-request",
    )
    arguments.update(overrides)
    return build_request(**arguments)


def _adapter(tmp_path: Path, backend=None) -> OmegaRecommendationAdapter:
    return OmegaRecommendationAdapter(
        backend or GroupedSyntheticBackend(), JsonlAuditStore(tmp_path / "audit.jsonl")
    )


# --- the mapping -------------------------------------------------------------


def test_admitted_skills_map_onto_the_contract():
    step = _step(5002)
    request = _request(5002)
    weights = dict(zip(LUNAR_LANDER_OBJECTIVES, step["signal"]["weights"]))
    recorded = {c["skill_id"]: c for c in step["candidates"]}
    tolerance = step["pds_tolerance"]

    assert [s.skill_id for s in request.admitted_skills] == sorted(
        c["skill_id"] for c in step["candidates"] if c["admitted"]
    )
    assert len(request.admitted_skills) == 5
    for skill in request.admitted_skills:
        c = recorded[skill.skill_id]
        raw = c["delta_r"] + min(c["delta_n"])
        assert skill.score == pytest.approx(
            c["delta_r"] + sum(w * d for w, d in zip(weights.values(), c["delta_n"])), abs=1e-9
        )
        assert skill.objective_deltas == dict(zip(LUNAR_LANDER_OBJECTIVES, c["delta_n"]))
        assert skill.admission_margin >= 0.0
        if raw >= 0.0:
            assert (skill.gate_type, skill.admission_margin, skill.epsilon) == ("CDS", raw, 0.0)
        else:
            assert skill.gate_type == "PDS"
            assert skill.admission_margin == pytest.approx(raw + tolerance)
            assert skill.epsilon == tolerance
        assert skill.weight_region_type == "FULL_SIMPLEX"
        assert skill.evidence_label == "OBSERVED"
    assert request.evidence_label == "OBSERVED"
    assert [w.weight for w in request.objective_weights] == step["signal"]["weights"]


def test_a_pds_only_admission_keeps_a_non_negative_margin():
    step = _step(5032)
    (skill,) = _request(5032).admitted_skills
    c = next(c for c in step["candidates"] if c["skill_id"] == skill.skill_id)
    raw = c["delta_r"] + min(c["delta_n"])
    assert raw < 0.0, "the fixture's admitted skill must need the tolerance"
    assert skill.gate_type == "PDS"
    assert skill.admission_margin == pytest.approx(raw + step["pds_tolerance"])
    assert skill.admission_margin >= 0.0
    assert skill.epsilon == step["pds_tolerance"]


def test_rejections_become_gate_failed_exclusions():
    for seed in (5008, 5034):
        step = _step(seed)
        request = _request(seed)
        recorded = {c["skill_id"]: c for c in step["candidates"]}
        excluded = {e.skill_id for e in request.exclusions}
        assert excluded == {c["skill_id"] for c in step["candidates"] if not c["admitted"]}
        assert not excluded & {s.skill_id for s in request.admitted_skills}
        for exclusion in request.exclusions:
            assert exclusion.reason_code == "GATE_FAILED"
            assert exclusion.stage == "CERTIFICATION"
            guard = recorded[exclusion.skill_id]["task_failure"]
            assert exclusion.reason == (GUARD_REASON if guard else PDS_REASON)
            assert not any(ch.isdigit() for ch in exclusion.reason)
            assert "'" not in exclusion.reason
    reasons = {e.reason for e in _request(5034).exclusions}
    assert reasons == {GUARD_REASON, PDS_REASON}, "5034 has both kinds of rejection"


def test_an_abstention_maps_to_no_admissible_skills():
    decision = _request(5034).subrep_decision
    assert decision.abstain is True
    assert decision.reason_code == NO_ADMISSIBLE_SKILLS
    assert decision.selected_skill_id is None
    assert decision.runner_up_skill_id is None


def test_the_decision_must_name_subreps_pick():
    for record in ARM_RECORDS:
        for item in replay_requests(record):
            assert item.request.subrep_decision.selected_skill_id == item.selected

    step = _step(5002)
    assert step["selected"] == "ppo_deterministic"
    with pytest.raises(DecisionMismatch) as raised:
        _build(step, selected_skill_id="ppo_stochastic")
    assert (raised.value.subrep_pick, raised.value.contract_pick) == (
        "ppo_stochastic",
        "ppo_deterministic",
    )
    with pytest.raises(DecisionMismatch):
        _build(step, selected_skill_id=None)
    with pytest.raises(DecisionMismatch):
        _build(_step(5034), selected_skill_id="ppo_deterministic")


def test_the_builder_checks_dimensions():
    step = _step(5002)
    with pytest.raises(ValueError, match="objective ids"):
        _build(step, weights=[0.2, 0.3, 0.5])
    with pytest.raises(ValueError, match="objective deltas"):
        _build(step, objective_ids=("Safety", "Fuel", "Time"), weights=[0.2, 0.3, 0.5])
    candidates = candidates_from_step(step)
    with pytest.raises(ValueError, match="repeat"):
        _build(step, candidates=candidates + candidates[:1])
    outside = replace(candidates[0], delta_r=-10_000.0)
    with pytest.raises(ValueError, match="below the negative tolerance"):
        _build(step, candidates=[outside, *candidates[1:]])
    with pytest.raises(ValueError, match="both admitted and a task failure"):
        Candidate("x", 0.0, (0.0, 0.0), admitted=True, task_failure=True)


def test_the_task_context_seeds_and_budget():
    held_out = _step(5002)
    context = _request(5002).to_dict()["task_context"]
    assert context["decision_seed"] == 5002
    assert context["flight_seed"] == 5002 + HELD_OUT_OFFSET == held_out["execution_seed"]
    assert context["pds_epsilon"] == held_out["signal"]["epsilon"]
    assert context["pds_tolerance"] == held_out["pds_tolerance"]
    assert set(context["metamo"]) == {"securing", "threshold", "approach"}
    assert not {"alpha", "cvar_tail_level"} & set(context)
    assert "result" not in json.dumps(context), "the explanation comes before the flight"

    same_seed = _request(5002, mode="same_seed").to_dict()["task_context"]
    assert same_seed["flight_seed"] == same_seed["decision_seed"] == 5002

    fixed_step = _step(5002, arm="fixed")
    fixed = _request(5002, arm="fixed").to_dict()["task_context"]
    assert fixed_step["modulators"] is None
    assert "metamo" not in fixed
    assert fixed["pds_epsilon"] == fixed_step["signal"]["epsilon"] == 0.1

    assert "metamo" not in task_context(
        decision_step=0, decision_seed=1, flight_seed=1, pds_epsilon=0.1, pds_tolerance=30.09
    )


# --- replay ------------------------------------------------------------------


def test_replay_with_the_synthetic_backend(tmp_path):
    items = replay_requests(_record("held_out", "adaptive"))
    results = explain(items, _adapter(tmp_path).recommend)
    statuses = {r["decision_seed"]: r["outcome"]["status"] for r in results}
    assert statuses == {5002: "accepted", 5032: "accepted", 5034: "abstained", 5008: "abstained"}
    for result in results:
        outcome = result["outcome"]
        assert outcome["attempts"][0]["status"] == "valid"
        assert outcome["selected_skill_id"] == result["subrep_selected"]
        assert outcome["subrep_decision"]["selected_skill_id"] == result["subrep_selected"]
        assert result["flight_seed"] == result["decision_seed"] + HELD_OUT_OFFSET
    lines = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4


def test_the_grouped_backend_fits_every_exclusion(tmp_path):
    request = _request(5008)
    assert len(request.exclusions) == 14
    stock = OmegaRecommendationAdapter(
        SyntheticOmegaBackend(), JsonlAuditStore(tmp_path / "stock.jsonl"), invalid_response_retries=0
    ).recommend(request)
    assert stock.status == "invalid_response"
    assert str(MAX_EXPLANATION_CHARS) in stock.error
    grouped = _adapter(tmp_path).recommend(request)
    assert grouped.status == "abstained"
    assert len(grouped.explanation) < MAX_EXPLANATION_CHARS


def _deltas_text(request, *skill_ids) -> str:
    """The deltas of the given skills, as a complete explanation states them."""
    skills = {s.skill_id: s for s in request.admitted_skills}
    return "".join(
        f" {skill_id} has "
        + " and ".join(f"a {name} delta of {value:.4f}" for name, value in skills[skill_id].objective_deltas.items())
        + "."
        for skill_id in skill_ids
    )


def test_the_fact_checker_handles_real_sized_numbers():
    request = _request(5002)
    skills = {s.skill_id: s for s in request.admitted_skills}
    decision = request.subrep_decision
    chosen = skills[decision.selected_skill_id]
    runner = skills[decision.runner_up_skill_id]
    fuel = chosen.objective_deltas["Fuel"]
    safety = chosen.objective_deltas["Safety"]
    assert fuel < 0.0 and abs(fuel - runner.objective_deltas["Fuel"]) > 0.01

    correct = (
        f"SubRep selected {chosen.skill_id} with score {chosen.score:.2f}, ahead of "
        f"{runner.skill_id} at {runner.score:.2f}. For {chosen.skill_id}, the Safety delta "
        f"of {safety:+.2f} and the Fuel delta of {fuel:+.2f}."
    ) + _deltas_text(request, runner.skill_id)
    assert explanation_findings(request, correct) == []

    wrong_skill = correct.replace(f"{fuel:+.2f}", f"{runner.objective_deltas['Fuel']:+.2f}")
    codes = [f.code for f in explanation_findings(request, wrong_skill)]
    assert "DELTA_MISMATCH" in codes

    wrong_sign = correct.replace(f"{fuel:+.2f}", f"{-fuel:+.2f}")
    codes = [f.code for f in explanation_findings(request, wrong_sign)]
    assert "DELTA_MISMATCH" in codes


def test_a_wrong_number_matching_the_context_passes():
    """Only scores, weights and deltas are checked against their owner.

    Any other number need only appear somewhere in the request. Here the PDS
    tolerance is quoted as the selected skill's admission margin: wrong, but
    the number is in the request, so the checks pass it.
    """
    request = _request(5002)
    decision = request.subrep_decision
    selected = next(s for s in request.admitted_skills if s.skill_id == decision.selected_skill_id)
    tolerance = request.task_context["pds_tolerance"]
    assert abs(selected.admission_margin - tolerance) > 1.0
    text = (
        f"SubRep selected {selected.skill_id} with score {selected.score:.2f}. "
        f"Its certificate admission margin is {tolerance:.2f}."
    ) + _deltas_text(request, *filter(None, (decision.selected_skill_id, decision.runner_up_skill_id)))
    assert explanation_findings(request, text) == []


def test_replay_refuses_other_arms():
    for arm in ("random_certified", "no_certification"):
        assert arm not in REPLAY_ARMS
        with pytest.raises(ValueError, match="does not select"):
            replay_requests({"arm": arm, "mode": "held_out", "steps": []})
    step = dict(_step(5002))
    del step["pds_tolerance"]
    with pytest.raises(ValueError, match="pds_tolerance"):
        replay_requests({"arm": "adaptive", "mode": "held_out", "steps": [step]})
    with pytest.raises(ValueError, match="not in the"):
        replay_requests(_record("held_out", "adaptive"), seeds=[1])


def test_the_run_script_replays_recorded_decisions(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "held_out").mkdir(parents=True)
    (run_dir / "held_out" / "adaptive.json").write_text(
        json.dumps(_record("held_out", "adaptive")), encoding="utf-8"
    )
    report_path = tmp_path / "report.json"
    code = run_script(
        [
            "replay", "--run-dir", str(run_dir), "--arm", "adaptive", "--mode", "held_out",
            "--seeds", "5002,5034", "--audit-path", str(tmp_path / "audit.jsonl"),
            "--report-path", str(report_path),
        ]
    )
    assert code == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert [r["decision_seed"] for r in report["results"]] == [5002, 5034]
    assert report["summary"]["valid_outcome_count"] == 2
    assert "one memory" in report["omega_memory"]
    assert report["backend"] == "synthetic"


def test_the_run_script_requires_live_provenance(tmp_path):
    with pytest.raises(SystemExit):
        run_script(["replay", "--run-dir", str(tmp_path), "--backend", "live", "--token", "t"])


# --- the MDN mode ------------------------------------------------------------


def _mdn_record(arm: str = "mdn") -> dict:
    return next(r for r in MDN_ARM_RECORDS if r["arm"] == arm)


def _mdn_step(seed: int, arm: str = "mdn") -> dict:
    return next(s for s in _mdn_record(arm)["steps"] if s["seed"] == seed)


@functools.lru_cache(maxsize=None)
def _recomputer() -> CvarRecomputer:
    return CvarRecomputer(
        cvar_seed=MDN_SOURCE["cvar_seed"],
        cvar_samples=MDN_SOURCE["cvar_samples"],
        observation_size=OBSERVATION_SIZE,
    )


@functools.lru_cache(maxsize=None)
def _mdn_request(seed: int, arm: str = "mdn"):
    record = {**_mdn_record(arm), "steps": [_mdn_step(seed, arm)]}
    return replay_requests(record, cvar=_recomputer())[0].request


def _region_margin(step: dict, candidate: dict) -> float:
    """delta_r plus the worst objective change over the MDN region, as the gate computes it."""
    from utils.support_geometry import worst_case_over_support_region

    support = np.asarray(step["mdn"]["support"], dtype=np.float32)
    return candidate["delta_r"] + worst_case_over_support_region(np.asarray(candidate["delta_n"]), support)


def test_a_region_pds_admission_maps_to_mdn_wx():
    step = _mdn_step(300047)
    tolerance = step["pds_tolerance"]
    skills = {s.skill_id: s for s in _mdn_request(300047).admitted_skills}
    region_only = [
        c for c in step["candidates"]
        if c["admitted"] and c["admission_route"] == "PDS"
        and c["delta_r"] + min(c["delta_n"]) + tolerance < 0.0
    ]
    assert region_only, "the fixture must hold a skill only the region admits"
    for c in (c for c in step["candidates"] if c["admitted"] and c["admission_route"] == "PDS"):
        skill = skills[c["skill_id"]]
        raw = _region_margin(step, c)
        assert skill.weight_region_type == "MDN_WX"
        assert skill.weight_region.wx_support_values == tuple(step["mdn"]["support"])
        assert skill.weight_region.mdn_alpha == tuple(step["mdn"]["concentration"])
        assert skill.weight_region.certification_context == tuple(step["psi"])
        assert skill.weight_region.wx_support_directions == ((1.0, 0.0), (0.0, 1.0))
        if raw >= 0.0:
            assert (skill.gate_type, skill.admission_margin, skill.epsilon) == ("CDS", raw, 0.0)
        else:
            assert skill.gate_type == "PDS"
            assert skill.admission_margin == pytest.approx(raw + tolerance)
            assert skill.epsilon == tolerance
        assert skill.admission_margin >= 0.0
    assert all(skills[c["skill_id"]].gate_type == "PDS" for c in region_only)


def test_a_cvar_only_admission_maps_to_cvar():
    step = _mdn_step(300139)
    request = _mdn_request(300139)
    assert request.subrep_decision.selected_skill_id == step["selected"] == "ppo_stochastic"
    skill = next(s for s in request.admitted_skills if s.skill_id == step["selected"])
    recorded = next(c for c in step["candidates"] if c["skill_id"] == skill.skill_id)
    assert recorded["admission_route"] == "CVAR"

    assert skill.gate_type == "CVAR"
    evidence = skill.cvar_evidence
    assert skill.admission_margin == evidence.cvar_value >= 0.0
    assert skill.epsilon == step["pds_tolerance"]
    assert evidence.cvar_confidence == step["signal"]["alpha"]
    assert evidence.cvar_samples == MDN_SOURCE["cvar_samples"]
    assert evidence.cvar_seed == _recomputer().seed(step, skill.skill_id)
    assert evidence.base_margin == pytest.approx(_region_margin(step, recorded) + step["pds_tolerance"])
    assert evidence.base_margin < 0.0
    assert skill.weight_region_type == "MDN_WX"
    assert skill.weight_region.wx_support_values == tuple(step["mdn"]["support"])
    payload = request.to_dict()["audit_only_certificate_evidence"]["skills"][skill.skill_id]
    assert payload["cvar_value"] == payload["certificate_admission_margin"]


def test_cvar_only_skills_beside_a_pds_pick():
    step = _mdn_step(300000)
    request = _mdn_request(300000)
    gates = {s.skill_id: s.gate_type for s in request.admitted_skills}
    assert "CVAR" in gates.values() and {"CDS", "PDS"} & set(gates.values())
    assert request.subrep_decision.selected_skill_id == step["selected"]
    assert gates[step["selected"]] != "CVAR"
    recorded = {c["skill_id"]: c["admission_route"] for c in step["candidates"] if c["admitted"]}
    assert {k for k, v in gates.items() if v == "CVAR"} == {k for k, v in recorded.items() if v == "CVAR"}


def test_mdn_rejections_name_both_gates():
    for arm, seed, reason in (
        ("mdn", 300045, MDN_REGION_PDS_CVAR_REASON),
        ("mdn_full_simplex", 300000, PDS_CVAR_REASON),
        ("mdn_selection", 300000, PDS_REASON),
    ):
        step = _mdn_step(seed, arm)
        guard = {c["skill_id"]: c["task_failure"] for c in step["candidates"]}
        request = _mdn_request(seed, arm)
        assert request.exclusions
        for exclusion in request.exclusions:
            assert exclusion.reason_code == "GATE_FAILED"
            assert exclusion.reason == (GUARD_REASON if guard[exclusion.skill_id] else reason)
            assert not any(ch.isdigit() for ch in exclusion.reason)
            assert "'" not in exclusion.reason
    assert _mdn_request(300045).subrep_decision.abstain is True


def test_the_other_mdn_arms_map_their_own_gates():
    full_simplex = _mdn_request(300000, "mdn_full_simplex")
    for skill in full_simplex.admitted_skills:
        if skill.gate_type == "CVAR":
            # CVaR over the MDN distribution, with no region on the PDS side.
            assert skill.weight_region.wx_support_values == (1.0, 1.0)
        else:
            assert skill.weight_region_type == "FULL_SIMPLEX"
    assert "CVAR" in {s.gate_type for s in full_simplex.admitted_skills}
    selection = _mdn_request(300000, "mdn_selection")
    assert {s.weight_region_type for s in selection.admitted_skills} == {"FULL_SIMPLEX"}
    assert [w.weight for w in selection.objective_weights] == _mdn_step(300000, "mdn_selection")["signal"]["weights"]


def _refused(step: dict) -> dict:
    """The step as a refused prediction would run it: MetaMo's weights, PDS over the full simplex."""
    refused = copy.deepcopy(step)
    refused["mdn"]["refused"] = True
    refused["signal"]["weights"] = list(step["metamo_weights"])
    weights = refused["signal"]["weights"]
    best = None
    for c in refused["candidates"]:
        passes = not c["task_failure"] and c["delta_r"] + min(c["delta_n"]) + step["pds_tolerance"] >= 0.0
        c["admitted"] = passes
        c["admission_route"] = "PDS" if passes else None
        c["gate_verdicts"] = None if c["task_failure"] else {"pds": passes}
        score = c["delta_r"] + sum(w * d for w, d in zip(weights, c["delta_n"]))
        if passes and (best is None or (-score, c["skill_id"]) < best[0]):
            best = ((-score, c["skill_id"]), c["skill_id"])
    refused["selected"] = None if best is None else best[1]
    return refused


def test_a_refused_step_is_explained_as_the_direct_mapping():
    step = _refused(_mdn_step(300000))
    (item,) = replay_requests({"arm": "mdn", "mode": "held_out", "steps": [step]})
    request = item.request
    assert {s.weight_region_type for s in request.admitted_skills} == {"FULL_SIMPLEX"}
    assert {s.gate_type for s in request.admitted_skills} <= {"CDS", "PDS"}
    assert [w.weight for w in request.objective_weights] == step["metamo_weights"]
    context = request.to_dict()["task_context"]
    assert (context["mode"], context["prediction_refused"]) == ("mdn", True)
    assert "cvar_tail_level" not in context
    assert {e.reason for e in request.exclusions} <= {GUARD_REASON, PDS_REASON}


def test_the_context_names_the_mode_and_alpha():
    step = _mdn_step(300139)
    context = _mdn_request(300139).to_dict()["task_context"]
    assert (context["mode"], context["prediction_refused"]) == ("mdn", False)
    assert context["cvar_tail_level"] == step["signal"]["alpha"]
    assert context["flight_seed"] == step["flight_seed"] == 300139 + HELD_OUT_OFFSET
    assert set(context["metamo"]) == {"securing", "threshold", "approach"}
    # MetaMo's own weights are not what this step scored with, so the request leaves them out.
    numbers = [v for v in context.values() if isinstance(v, float)] + list(context["metamo"].values())
    assert not set(step["metamo_weights"]) & set(numbers)
    assert set(step["metamo_weights"]).isdisjoint(
        w.weight for w in _mdn_request(300139).objective_weights
    )

    selection = _mdn_request(300000, "mdn_selection").to_dict()["task_context"]
    assert selection["mode"] == "mdn" and "cvar_tail_level" not in selection

    direct = _request(5002).to_dict()["task_context"]
    assert direct["mode"] == "direct"
    assert not {"prediction_refused", "cvar_tail_level", "alpha"} & set(direct)


def test_metamo_weights_quoted_as_the_scored_weights_are_flagged():
    """An MDN-mode step scores with the MDN's mean, so MetaMo's own weights are not its weights."""
    step = _mdn_step(300139)
    request = _mdn_request(300139)
    scored, metamo = step["signal"]["weights"][0], step["metamo_weights"][0]
    assert abs(scored - metamo) > 0.01
    decision = request.subrep_decision
    gates = {s.skill_id: s.gate_type for s in request.admitted_skills}
    cvar = " It was admitted by CVaR." if gates[step["selected"]] == "CVAR" else ""
    selected = f"SubRep selected {step['selected']}.{cvar}" + _deltas_text(
        request, *filter(None, (decision.selected_skill_id, decision.runner_up_skill_id))
    )
    assert explanation_findings(request, f"{selected} Safety carries weight {scored:.3f}.") == []
    codes = {f.code for f in explanation_findings(request, f"{selected} Safety carries weight {metamo:.3f}.")}
    assert "WEIGHT_MISMATCH" in codes


def test_the_replayed_cvar_values_match_the_run():
    from certification.cvar_test import CVaRGate
    from certification.pds_test import PDSGate
    from demo.run_lunar_lander_metamo import OBS_DIM

    assert OBS_DIM == OBSERVATION_SIZE
    recomputer = _recomputer()
    checked = 0
    for arm, region in (("mdn", True), ("mdn_full_simplex", False)):
        for step in _mdn_record(arm)["steps"]:
            gate = CVaRGate(confidence=step["signal"]["alpha"], n_samples=recomputer.cvar_samples)
            pds = PDSGate(epsilon=step["pds_tolerance"])
            support = np.asarray(step["mdn"]["support"], dtype=np.float32)
            for c in step["candidates"]:
                if c["task_failure"]:
                    continue
                value = gate.get_cvar(c["delta_r"], np.asarray(c["delta_n"]),
                                      np.asarray(step["mdn"]["concentration"]),
                                      seed=recomputer.seed(step, c["skill_id"]))
                admits = (pds.admit(c["delta_r"], np.asarray(c["delta_n"]), support_values=support)
                          if region else pds.admit(c["delta_r"], np.asarray(c["delta_n"])))
                assert (value >= 0.0, admits) == (c["gate_verdicts"]["cvar"], c["gate_verdicts"]["pds"])
                checked += 1
    assert checked > 20

    step = _mdn_step(300139)
    rejected = next(c for c in step["candidates"] if c["gate_verdicts"] == {"pds": False, "cvar": False})
    with pytest.raises(ValueError, match="has the CVAR route but verdicts"):
        recomputer.evidence(step, rejected)
    with pytest.raises(ValueError, match="is negative, but the run admitted it by CVaR"):
        recomputer.evidence(step, {**rejected, "gate_verdicts": {"pds": False, "cvar": True}})


def test_an_mdn_replay_without_the_recomputer_is_refused():
    with pytest.raises(ValueError, match="needs a CvarRecomputer"):
        replay_requests({**_mdn_record(), "steps": [_mdn_step(300139)]})


class CvarConcernBackend(GroupedSyntheticBackend):
    """The synthetic reply, plus a CVAR_ONLY_ADMISSION concern on every selection."""

    def complete(self, prompt, request_id, timeout_seconds):
        reply = json.loads(super().complete(prompt, request_id, timeout_seconds))
        if not reply["abstain"]:
            prefix = f"audit_only_certificate_evidence.skills.{reply['selected_skill_id']}"
            reply["advisory_concerns"] = [
                {
                    "code": "CVAR_ONLY_ADMISSION",
                    "message": "Only the CVaR gate admitted the selected skill.",
                    "evidence_refs": [f"{prefix}.gate_type", f"{prefix}.cvar_value"],
                }
            ]
        return json.dumps(reply, sort_keys=True)


def test_the_cvar_only_concern_needs_a_cvar_pick(tmp_path):
    adapter = OmegaRecommendationAdapter(
        CvarConcernBackend(), JsonlAuditStore(tmp_path / "audit.jsonl"), invalid_response_retries=0
    )
    accepted = adapter.recommend(_mdn_request(300139))
    assert accepted.status == "accepted"
    assert accepted.response["advisory_concerns"][0]["code"] == "CVAR_ONLY_ADMISSION"
    refused = adapter.recommend(_mdn_request(300000))
    assert refused.status == "invalid_response"
    assert refused.selected_skill_id == _mdn_step(300000)["selected"]


def _with_selected_base_margin(request, base_margin):
    """The request with its selected CVAR skill's base margin replaced, as CVaR alone would issue it."""
    selected = request.subrep_decision.selected_skill_id
    skills = tuple(
        replace(skill, cvar_evidence=replace(skill.cvar_evidence, base_margin=base_margin))
        if skill.skill_id == selected
        else skill
        for skill in request.admitted_skills
    )
    return replace(request, admitted_skills=skills)


@pytest.mark.parametrize(
    ("base_margin", "status"),
    [
        pytest.param(None, "accepted", id="base-gate-rejected"),
        pytest.param(0.3, "invalid_response", id="base-gate-passed"),
        pytest.param("none", "invalid_response", id="no-base-margin"),
    ],
)
def test_the_cvar_only_concern_needs_a_rejecting_base_gate(tmp_path, base_margin, status):
    """CVaR alone admitted the pick only when its base gate rejected it; the two refs stay enough."""
    request = _mdn_request(300139)
    if base_margin == "none":
        request = _with_selected_base_margin(request, None)
    elif base_margin is not None:
        request = _with_selected_base_margin(request, base_margin)
    adapter = OmegaRecommendationAdapter(
        CvarConcernBackend(), JsonlAuditStore(tmp_path / "audit.jsonl"), invalid_response_retries=0
    )

    outcome = adapter.recommend(request)

    assert outcome.status == status
    if status == "invalid_response":
        assert "its base gate rejected" in outcome.error


def test_the_cvar_prompt_covers_both_settings():
    """The CVaR rule no longer says the base gate rejected every CVAR skill."""
    from integration.omegaclaw.adapter import build_recommendation_prompt

    prompt = build_recommendation_prompt(_mdn_request(300139))
    assert "was admitted by CVaR" in prompt
    assert "rejected by its base gate" not in prompt
    assert "base_margin, when present" in prompt


def test_mdn_replay_with_the_synthetic_backend(tmp_path):
    items = [
        item
        for record in MDN_ARM_RECORDS
        for item in replay_requests(record, cvar=_recomputer())
    ]
    results = explain(items, _adapter(tmp_path).recommend)
    for result in results:
        outcome = result["outcome"]
        assert outcome["status"] == ("abstained" if result["subrep_selected"] is None else "accepted")
        assert outcome["attempts"][0]["status"] == "valid"
        assert outcome["selected_skill_id"] == result["subrep_selected"]
    assert any("CVAR" in result["gate_types"].values() for result in results)
    assert len((tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()) == len(items)


def test_the_metta_format_runs_end_to_end(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "held_out").mkdir(parents=True)
    (run_dir / "held_out" / "mdn.json").write_text(json.dumps(_mdn_record()), encoding="utf-8")
    (run_dir / "run_info.json").write_text(
        json.dumps({"settings_sha256": MDN_SOURCE["settings_sha256"], "settings_content": {
            "torch_seed": MDN_SOURCE["cvar_seed"], "cvar_samples": MDN_SOURCE["cvar_samples"]}}),
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"
    code = run_script(
        [
            "replay", "--run-dir", str(run_dir), "--arm", "mdn", "--mode", "held_out",
            "--seeds", "300139", "--evidence-format", "metta",
            "--audit-path", str(tmp_path / "audit.jsonl"), "--report-path", str(report_path),
        ]
    )
    assert code == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    (result,) = report["results"]
    assert report["evidence_format"] == "metta"
    assert report["replay"]["cvar_values_recomputed"] is True
    assert result["outcome"]["status"] == "accepted"
    assert result["outcome"]["attempts"][0]["evidence_format"] == "metta"
    assert result["gate_types"]["ppo_stochastic"] == "CVAR"


# --- live --------------------------------------------------------------------

DEVELOPMENT_SETTINGS = (
    Path(__file__).resolve().parents[3]
    / "experiments" / "lunar_lander_adaptive" / "development_settings.json"
)
# Development seeds; the first is not the torch seed (1), so the two cannot be confused.
FIRST_SEED = 2
STEPS = 2


def _metamo_available() -> bool:
    from bridge._loader import is_available

    return is_available()


live = pytest.mark.skipif(
    not _metamo_available(),
    reason="MetaMo checkout not found (see bridge/_loader.py for search paths)",
)


class ConcernBackend(GroupedSyntheticBackend):
    """The synthetic reply, plus an advisory concern on every selection."""

    def complete(self, prompt, request_id, timeout_seconds):
        reply = json.loads(super().complete(prompt, request_id, timeout_seconds))
        if not reply["abstain"]:
            skill = reply["selected_skill_id"]
            reply["advisory_concerns"] = [
                {
                    "code": "LOW_CERTIFICATE_MARGIN",
                    "message": "The certificate margin is worth a look.",
                    "evidence_refs": [
                        f"audit_only_certificate_evidence.skills.{skill}.certificate_admission_margin"
                    ],
                }
            ]
        return json.dumps(reply, sort_keys=True)


class FailingBackend:
    def complete(self, prompt, request_id, timeout_seconds):
        raise ConnectionError("Omega is not reachable")


@pytest.fixture(scope="module")
def live_runs(tmp_path_factory):
    """The same short loop three times: without OmegaClaw, with a concern, with a failing backend."""
    from experiments.lunar_lander_adaptive.run_evaluation import load_settings
    import demo.run_lunar_lander_metamo as lunar_demo
    from integration.metamo_omegaclaw import run_live

    settings = load_settings(DEVELOPMENT_SETTINGS)
    offset = settings["held_out_execution_offset"]
    tmp = tmp_path_factory.mktemp("live")
    log: list[tuple] = []

    class LoggedEpisodes(lunar_demo.LiveEpisodes):
        def execute(self, skill_id, seed):
            log.append(("flight", seed))
            return super().execute(skill_id, seed)

    concern_adapter = OmegaRecommendationAdapter(ConcernBackend(), JsonlAuditStore(tmp / "c.jsonl"))

    def logged_explain(request):
        log.append(("explain", request.task_context["flight_seed"]))
        return concern_adapter.recommend(request)

    common = dict(settings=settings, first_seed=FIRST_SEED, steps=STEPS,
                  flight_seed_offset=offset, candidates="ppo")
    plain = run_live(explain=None, **common)
    explained = run_live(explain=logged_explain, make_episodes=LoggedEpisodes, **common)
    failing_adapter = OmegaRecommendationAdapter(FailingBackend(), JsonlAuditStore(tmp / "f.jsonl"))
    failing = run_live(explain=failing_adapter.recommend, **common)
    return {"plain": plain, "explained": explained, "failing": failing, "log": log,
            "offset": offset, "torch_seed": int(settings["torch_seed"])}


@live
def test_live_explanations_come_before_execution(live_runs):
    log = live_runs["log"]
    offset = live_runs["offset"]
    expected = []
    for k in range(STEPS):
        flight = FIRST_SEED + k + offset
        expected += [("explain", flight), ("flight", flight)]
    assert log == expected
    assert len(live_runs["explained"]["controller"].explanations) == STEPS


@live
def test_live_uses_the_decision_seed_not_the_torch_seed(live_runs):
    run = live_runs["explained"]
    explanations = run["controller"].explanations
    assert [e["decision_seed"] for e in explanations] == [s["seed"] for s in run["steps"]]
    assert [e["decision_seed"] for e in explanations] == [FIRST_SEED + k for k in range(STEPS)]
    assert run["controller"].seed == live_runs["torch_seed"]
    assert live_runs["torch_seed"] not in [e["decision_seed"] for e in explanations]
    assert [e["flight_seed"] for e in explanations] == [s["execution_seed"] for s in run["steps"]]


@live
def test_explaining_changes_no_decision(live_runs):
    plain = live_runs["plain"]["steps"]
    assert json.dumps(live_runs["explained"]["steps"]) == json.dumps(plain)
    explained = live_runs["explained"]["controller"]
    assert [e["subrep_selected"] for e in explained.explanations] == [s["selected"] for s in plain]
    assert all(
        e["outcome"]["status"] in ("accepted", "abstained") for e in explained.explanations
    )


@live
def test_an_advisory_concern_does_not_change_the_pick(live_runs):
    explanations = live_runs["explained"]["controller"].explanations
    selected = [e for e in explanations if e["subrep_selected"] is not None]
    assert selected, "the development seeds must give at least one selection"
    for entry in selected:
        assert entry["advisory_concern_codes"] == ["LOW_CERTIFICATE_MARGIN"]
        assert entry["outcome"]["selected_skill_id"] == entry["subrep_selected"]
    assert json.dumps(live_runs["explained"]["steps"]) == json.dumps(live_runs["plain"]["steps"])


@live
def test_a_backend_failure_keeps_the_decision(live_runs):
    failing = live_runs["failing"]
    assert json.dumps(failing["steps"]) == json.dumps(live_runs["plain"]["steps"])
    for entry in failing["controller"].explanations:
        assert entry["outcome"]["status"] == "backend_error"
        assert entry["outcome"]["subrep_decision"]["selected_skill_id"] == entry["subrep_selected"]


def test_live_direct_mapping_refuses_an_unknown_gate():
    from integration.metamo_omegaclaw import run_live

    settings = {**json.loads(DEVELOPMENT_SETTINGS.read_text(encoding="utf-8")), "gates": "nonsense"}
    with pytest.raises(ValueError, match="explained with gates"):
        run_live(settings, first_seed=FIRST_SEED, steps=1, flight_seed_offset=0, explain=None)


def test_a_cvar_alone_admission_with_a_passing_base_gate_maps_to_cvar():
    """Where CVaR decides alone, a CVaR admission's base gate may also have passed."""
    from integration.metamo_omegaclaw.requests import CVAR_REASON, MdnCertification
    from integration.omegaclaw.contracts import CvarEvidence

    evidence = CvarEvidence(cvar_value=150.0, cvar_confidence=0.1, cvar_samples=100, cvar_seed=3)
    passing = Candidate("lands", 200.0, (120.0, -60.0), admitted=True, route="CVAR", margin=150.0, cvar=evidence)
    rejected = Candidate("drifts", -10.0, (5.0, -40.0), admitted=False)
    common = dict(objective_ids=LUNAR_LANDER_OBJECTIVES, weights=(0.6, 0.4), tolerance=10.0,
                  candidates=[passing, rejected], selected_skill_id="lands",
                  task_context={"environment": "MO-LunarLander"}, request_id="cvar-alone")

    def certification(alone):
        return MdnCertification(psi=(0.0,) * 8, concentration=(5.0, 2.0), support=(1.0, 1.0),
                                region=False, cvar=True, cvar_alone=alone)

    request = build_request(**common, certification=certification(True))
    (skill,) = request.admitted_skills
    assert skill.gate_type == "CVAR" and skill.admission_margin == 150.0
    assert skill.cvar_evidence.base_margin == 200.0 - 60.0 + 10.0 > 0.0
    assert skill.weight_region_type == "MDN_WX" and skill.weight_region.wx_support_values == (1.0, 1.0)
    assert request.exclusions[0].reason == CVAR_REASON
    with pytest.raises(ValueError, match="passes the PDS gate"):
        build_request(**common, certification=certification(False))
    with pytest.raises(ValueError, match="cvar_alone needs a CVaR gate"):
        MdnCertification(psi=(0.0,), concentration=(1.0, 1.0), support=(1.0, 1.0),
                         region=False, cvar=False, cvar_alone=True)


def _direct_cvar_ready() -> bool:
    if not _metamo_available():
        return False
    repo = DEVELOPMENT_SETTINGS.parents[2]
    settings = json.loads(DEVELOPMENT_SETTINGS.read_text(encoding="utf-8"))
    return (repo / settings["mdn"]).is_file() and (repo / "models" / "pilot_ppo.pt").is_file()


live_direct_cvar = pytest.mark.skipif(
    not _direct_cvar_ready(),
    reason="needs MetaMo, the MDN the direct mapping's CVaR uses, and the PPO checkpoint",
)


@pytest.fixture(scope="module", params=["pds-or-cvar", "cvar"])
def direct_cvar_runs(request, tmp_path_factory):
    """The direct mapping with a CVaR gate, twice: without OmegaClaw, and with it."""
    from experiments.lunar_lander_adaptive.run_evaluation import load_settings
    from integration.metamo_omegaclaw import run_live

    settings = {**load_settings(DEVELOPMENT_SETTINGS), "gates": request.param}
    adapter = _adapter(tmp_path_factory.mktemp(f"direct_{request.param}"))
    requests = []

    def recorded_explain(explanation_request):
        requests.append(explanation_request)
        return adapter.recommend(explanation_request)

    common = dict(settings=settings, first_seed=FIRST_SEED, steps=STEPS, flight_seed_offset=0,
                  candidates="tradeoff")
    plain = run_live(explain=None, **common)
    explained = run_live(explain=recorded_explain, **common)
    return {"gates": request.param, "plain": plain, "explained": explained, "requests": requests}


@live_direct_cvar
def test_live_direct_mapping_explains_its_cvar_decisions(direct_cvar_runs):
    from integration.metamo_omegaclaw.requests import CVAR_REASON, GUARD_REASON, PDS_CVAR_REASON

    alone = direct_cvar_runs["gates"] == "cvar"
    explanations = direct_cvar_runs["explained"]["controller"].explanations
    assert len(explanations) == STEPS
    for entry in explanations:
        assert "error" not in entry
        assert entry["mode"] == "direct"
        assert entry["outcome"]["status"] in ("accepted", "abstained")
    cvar_skills = [s for r in direct_cvar_runs["requests"] for s in r.admitted_skills if s.gate_type == "CVAR"]
    assert cvar_skills, "the tradeoff candidates on the development seeds give CVaR admissions"
    for skill in cvar_skills:
        assert skill.weight_region_type == "MDN_WX"
        assert skill.weight_region.wx_support_values == (1.0, 1.0)
        assert skill.admission_margin == skill.cvar_evidence.cvar_value >= 0.0
    for request in direct_cvar_runs["requests"]:
        assert "cvar_tail_level" in request.task_context
        if alone:
            assert all(s.gate_type == "CVAR" for s in request.admitted_skills)
        reasons = {e.reason for e in request.exclusions} - {GUARD_REASON}
        assert reasons <= {CVAR_REASON if alone else PDS_CVAR_REASON}


@live_direct_cvar
def test_explaining_changes_no_direct_cvar_decision(direct_cvar_runs):
    plain, explained = direct_cvar_runs["plain"], direct_cvar_runs["explained"]
    assert json.dumps(explained["steps"]) == json.dumps(plain["steps"])
    assert [e["subrep_selected"] for e in explained["controller"].explanations] == [
        s["selected"] for s in plain["steps"]
    ]


@live
def test_a_live_abstention_is_explained_as_one(tmp_path):
    from experiments.lunar_lander_adaptive.run_evaluation import load_settings
    from integration.metamo_omegaclaw import run_live

    settings = load_settings(DEVELOPMENT_SETTINGS)
    adapter = _adapter(tmp_path)
    run = run_live(settings, first_seed=FIRST_SEED, steps=1, flight_seed_offset=0,
                   explain=adapter.recommend, candidates="ci")
    (entry,) = run["controller"].explanations
    assert run["steps"][0]["selected"] is None
    assert entry["subrep_selected"] is None
    assert entry["outcome"]["status"] == "abstained"
    assert entry["flight_seed"] == entry["decision_seed"] == FIRST_SEED


# --- live, the MDN mode --------------------------------------------------------

REPO = Path(__file__).resolve().parents[3]
COMPARISON_SETTINGS = REPO / "experiments" / "lunar_lander_mdn" / "frozen_settings.json"
# The comparison's first sequence, whose first step is in the fixtures (mdn 300000):
# a PDS pick with skills CVaR alone admitted beside it.
MDN_FIRST_SEED = 300000
MDN_STEPS = 2


def _mdn_live_ready() -> bool:
    if not _metamo_available():
        return False
    settings = json.loads(COMPARISON_SETTINGS.read_text(encoding="utf-8"))
    return (REPO / settings["checkpoint"]).is_file() and (REPO / "models" / "pilot_ppo.pt").is_file()


live_mdn = pytest.mark.skipif(
    not _mdn_live_ready(),
    reason="needs MetaMo, the MDN checkpoint and the PPO checkpoint the tradeoff candidates use",
)


@pytest.fixture(scope="module")
def mdn_live_runs(tmp_path_factory):
    """The MDN mode's loop twice, with the comparison's settings: without OmegaClaw, and with it."""
    import demo.run_lunar_lander_metamo as lunar_demo
    from experiments.lunar_lander_mdn.loop import load_settings
    from integration.metamo_omegaclaw import run_live

    settings = load_settings(COMPARISON_SETTINGS)
    offset = int(settings["held_out_execution_offset"])
    log: list[tuple] = []

    class LoggedEpisodes(lunar_demo.LiveEpisodes):
        def execute(self, skill_id, seed):
            log.append(("flight", seed))
            return super().execute(skill_id, seed)

    adapter = _adapter(tmp_path_factory.mktemp("mdn_live"))
    requests = []

    def logged_explain(request):
        log.append(("explain", request.task_context["flight_seed"]))
        requests.append(request)
        return adapter.recommend(request)

    common = dict(settings=settings, first_seed=MDN_FIRST_SEED, steps=MDN_STEPS, flight_seed_offset=offset)
    plain = run_live(explain=None, **common)
    explained = run_live(explain=logged_explain, make_episodes=LoggedEpisodes, **common)
    return {"plain": plain, "explained": explained, "log": log, "offset": offset, "requests": requests}


@live_mdn
def test_live_mdn_explanations_come_before_execution(mdn_live_runs):
    run = mdn_live_runs["explained"]
    assert run["mode"] == "mdn"
    expected = []
    for k in range(MDN_STEPS):
        flight = MDN_FIRST_SEED + k + mdn_live_runs["offset"]
        expected += [("explain", flight), ("flight", flight)]
    assert mdn_live_runs["log"] == expected
    explanations = run["controller"].explanations
    assert len(explanations) == MDN_STEPS
    for entry in explanations:
        assert "error" not in entry
        assert entry["outcome"]["status"] in ("accepted", "abstained")
        assert entry["mode"] == "mdn" and entry["prediction_refused"] is False
    assert any("CVAR" in entry["gate_types"].values() for entry in explanations)


@live_mdn
def test_explaining_changes_no_mdn_decision(mdn_live_runs):
    plain, explained = mdn_live_runs["plain"], mdn_live_runs["explained"]
    assert json.dumps(explained["steps"]) == json.dumps(plain["steps"])
    # StepRecord.mdn: the prediction and whether it was used, with psi.
    assert [r.mdn for r in explained["controller"].history] == [r.mdn for r in plain["controller"].history]
    assert [e["subrep_selected"] for e in explained["controller"].explanations] == [
        s["selected"] for s in plain["steps"]
    ]


@live_mdn
def test_the_live_mdn_loop_matches_the_comparison(mdn_live_runs):
    """The live loop's first step is the comparison's own record of that start."""
    live = mdn_live_runs["explained"]["steps"][0]
    recorded = _mdn_step(MDN_FIRST_SEED)
    assert live["seed"] == recorded["seed"]
    assert live["selected"] == recorded["selected"]
    assert live["signal"] == recorded["signal"]
    assert live["mdn_prediction"]["support"] == recorded["mdn"]["support"]
    routes = {c["skill_id"]: (c["admitted"], c["admission_route"]) for c in live["candidates"]}
    assert routes == {c["skill_id"]: (c["admitted"], c["admission_route"]) for c in recorded["candidates"]}


@live_mdn
def test_the_live_mdn_hook_recomputes_cvar_values(mdn_live_runs):
    """The live hook computes each CVaR value again from the derived seed, as the replay does."""
    live = {s.skill_id: s.cvar_evidence for s in mdn_live_runs["requests"][0].admitted_skills
            if s.gate_type == "CVAR"}
    replayed = {s.skill_id: s.cvar_evidence for s in _mdn_request(MDN_FIRST_SEED).admitted_skills
                if s.gate_type == "CVAR"}
    assert live, "the comparison's first start has skills CVaR alone admitted"
    assert live == replayed


def test_live_refuses_a_mode_the_settings_do_not_run():
    from integration.metamo_omegaclaw import run_live

    development = json.loads(DEVELOPMENT_SETTINGS.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="run the 'direct' mode, not 'mdn'"):
        run_live(development, first_seed=FIRST_SEED, steps=1, flight_seed_offset=0, explain=None, mode="mdn")
    comparison = json.loads(COMPARISON_SETTINGS.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="run the 'mdn' mode, not 'direct'"):
        run_live(comparison, first_seed=MDN_FIRST_SEED, steps=1, flight_seed_offset=0, explain=None,
                 mode="direct")
