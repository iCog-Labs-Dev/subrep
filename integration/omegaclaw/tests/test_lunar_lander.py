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

The live tests fly a short MetaMo loop on development seeds and need MetaMo.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from integration.omegaclaw.adapter import OmegaRecommendationAdapter
from integration.omegaclaw.audit import JsonlAuditStore
from integration.omegaclaw.claims import explanation_findings
from integration.omegaclaw.contracts import MAX_EXPLANATION_CHARS, NO_ADMISSIBLE_SKILLS
from integration.omegaclaw.lunar_lander import (
    LUNAR_LANDER_OBJECTIVES,
    REPLAY_ARMS,
    Candidate,
    DecisionMismatch,
    GroupedSyntheticBackend,
    build_request,
    candidates_from_step,
    explain,
    replay_requests,
    task_context,
)
from integration.omegaclaw.lunar_lander.__main__ import main as run_script
from integration.omegaclaw.lunar_lander.requests import GUARD_REASON, PDS_REASON
from integration.omegaclaw.synthetic_backend import SyntheticOmegaBackend

FIXTURES = Path(__file__).with_name("data") / "lunar_lander_steps.json"
ARM_RECORDS = json.loads(FIXTURES.read_text(encoding="utf-8"))["arm_records"]
HELD_OUT_OFFSET = 10000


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
    )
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
    )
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
    from integration.omegaclaw.lunar_lander import run_live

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


def test_live_refuses_settings_where_cvar_admits():
    from integration.omegaclaw.lunar_lander import run_live

    settings = {**json.loads(DEVELOPMENT_SETTINGS.read_text(encoding="utf-8")), "gates": "pds-or-cvar"}
    with pytest.raises(ValueError, match="PDS gate alone"):
        run_live(settings, first_seed=FIRST_SEED, steps=1, flight_seed_offset=0, explain=None)


@live
def test_a_live_abstention_is_explained_as_one(tmp_path):
    from experiments.lunar_lander_adaptive.run_evaluation import load_settings
    from integration.omegaclaw.lunar_lander import run_live

    settings = load_settings(DEVELOPMENT_SETTINGS)
    adapter = _adapter(tmp_path)
    run = run_live(settings, first_seed=FIRST_SEED, steps=1, flight_seed_offset=0,
                   explain=adapter.recommend, candidates="ci")
    (entry,) = run["controller"].explanations
    assert run["steps"][0]["selected"] is None
    assert entry["subrep_selected"] is None
    assert entry["outcome"]["status"] == "abstained"
    assert entry["flight_seed"] == entry["decision_seed"] == FIRST_SEED
