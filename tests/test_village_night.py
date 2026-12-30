"""Tests for running a village night as a chain of certified decisions."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("hyperon")

from village_sim.contexts import partition_of
from village_sim.night import Assessment, NightRunner, _best_assessed, _should_wait
from village_sim.weights import SCENARIO_WEIGHTS, scenario_weights
from village_sim.options import PROTECTED_WAIT
from village_sim.mission import VillageMission
from village_sim.state import dusk_state
from utils.mdn_selection import robust_raw_score


@pytest.fixture(scope="module")
def runner():
    return NightRunner(model_seeds=6)


@pytest.fixture(scope="module")
def raid_night(runner):
    from demo.run_village_night import SCENARIOS

    return runner.run(seed=4, start=SCENARIOS["raid_at_dusk"]())


def test_scenario_weights_are_simplex_points_for_every_partition():
    for weights in SCENARIO_WEIGHTS.values():
        assert len(weights) == 6
        assert sum(weights) == pytest.approx(1.0) and min(weights) >= 0.0
    assert np.allclose(scenario_weights(dusk_state()), SCENARIO_WEIGHTS["dusk"])


def test_a_night_ends_and_records_its_outcome(raid_night):
    assert raid_night.final_state.night_over(VillageMission())
    ticks = [d.world_tick for d in raid_night.decisions]
    assert ticks == sorted(ticks) and len(set(ticks)) == len(ticks)
    record = json.loads(json.dumps(raid_night.to_dict()))
    assert record["task_status"] == raid_night.task_status
    assert len(record["decisions"]) == len(raid_night.decisions)


def test_nights_are_reproducible(runner):
    first = runner.run(seed=2)
    again = runner.run(seed=2)
    assert [(d.world_tick, d.chosen, d.steps) for d in first.decisions] == [
        (d.world_tick, d.chosen, d.steps) for d in again.decisions
    ]
    assert first.final_state == again.final_state


def test_selection_rule_validation_and_default_decision_logging(runner):
    with pytest.raises(ValueError, match="selection_rule.*mean.*robust_raw"):
        NightRunner(selection_rule="robust")

    night = runner.run(seed=0)
    assert all(decision.selection_rule == "mean" for decision in night.decisions)


def test_should_wait_uses_the_active_selection_rule():
    # 0.30 - 0.45 = -0.15, so a positive raw score below baseline still waits.
    assert _should_wait("robust_raw", 0.30, 0.45)
    # 0.45 - 0.45 = 0; equality waits.
    assert _should_wait("robust_raw", 0.45, 0.45)
    # 0.50 - 0.45 = 0.05 positive, so it acts.
    assert not _should_wait("robust_raw", 0.50, 0.45)

    # 0.0 and -0.10 do not beat baseline improvement score 0.
    assert _should_wait("mean", 0.0)
    assert _should_wait("mean", -0.10)
    # 0.10 beats baseline improvement score 0.
    assert not _should_wait("mean", 0.10)


def _hand_assessment(option_id, score, robust_score):
    return Assessment(
        option_id=option_id,
        gate=None,
        mean_delta_r=robust_score,
        mean_delta_n=(0.0,) * 6,
        lower_bound=score,
        mean_option_steps=1.0,
        score=score,
        mean_raw_r=robust_score,
        mean_raw_n=(0.0,) * 6,
        mean_baseline_r=0.0,
        mean_baseline_n=(0.0,) * 6,
        robust_score=robust_score,
        baseline_robust_score=0.0,
    )


def test_ungated_ranking_uses_rule_and_lexical_tie_break():
    mean_better = _hand_assessment("mean_better", score=0.8, robust_score=-0.2)
    robust_better = _hand_assessment("robust_better", score=0.3, robust_score=0.7)

    # Mean picks 0.8; robust picks 0.7.
    assert _best_assessed([robust_better, mean_better], "mean") == ("mean_better", 0.8)
    assert _best_assessed([mean_better, robust_better], "robust_raw") == ("robust_better", 0.7)

    tied_mean_a = _hand_assessment("a_option", score=0.5, robust_score=0.1)
    tied_mean_b = _hand_assessment("b_option", score=0.5, robust_score=0.1)
    assert _best_assessed([tied_mean_b, tied_mean_a], "mean") == ("a_option", 0.5)

    tied_raw_a = _hand_assessment("a_option", score=0.1, robust_score=0.5)
    tied_raw_b = _hand_assessment("b_option", score=0.1, robust_score=0.5)
    assert _best_assessed([tied_raw_b, tied_raw_a], "robust_raw") == ("a_option", 0.5)


def test_every_choice_is_admitted_and_best_or_a_protected_wait(raid_night):
    for decision in raid_night.decisions:
        admitted = {a.option_id: a for a in decision.assessments if a.gate is not None}
        if decision.chosen == PROTECTED_WAIT.option_id:
            assert not admitted or max(a.score for a in admitted.values()) <= 0.0
            continue
        assert decision.chosen in admitted
        assert decision.score == pytest.approx(max(a.score for a in admitted.values()))


def test_weights_follow_the_situation_at_each_decision(raid_night):
    for decision in raid_night.decisions:
        assert decision.weights == SCENARIO_WEIGHTS[decision.partition]


def test_every_admission_has_a_consistent_certificate(raid_night):
    certificates = {c.skill_id: c for c in raid_night.certificates}
    assert len(certificates) == len(raid_night.certificates)
    for decision in raid_night.decisions:
        label = f"night-4-tick-{decision.world_tick}"
        for assessment in decision.assessments:
            skill_id = f"{assessment.option_id}@{label}"
            if assessment.gate is None:
                assert skill_id not in certificates
                continue
            cert = certificates[skill_id]
            assert cert.context_id == label and cert.gate_type == assessment.gate
            assert cert.lower_bound == pytest.approx(assessment.lower_bound)
            assert cert.lower_bound >= -cert.epsilon


def test_without_options_the_agent_waits_until_the_contract_fails():
    night = NightRunner(options=(), model_seeds=2).run(seed=0)
    assert night.task_status == "failed"
    assert {d.chosen for d in night.decisions} == {PROTECTED_WAIT.option_id}
    assert night.final_state.world_tick >= 23000


def test_each_choice_is_reported_as_it_is_made_and_matches_its_decision(runner):
    choices = []
    night = runner.run(seed=0, on_choice=choices.append)
    assert len(choices) == len(night.decisions)
    for choice, decision in zip(choices, night.decisions):
        assert (choice.index, choice.world_tick, choice.partition) == (
            decision.index, decision.world_tick, decision.partition)
        assert choice.weights == decision.weights
        assert choice.assessments == decision.assessments
        assert (choice.chosen, choice.score) == (decision.chosen, decision.score)


def test_each_decision_is_reported_once_its_option_has_run(runner):
    reported = []
    night = runner.run(seed=0, on_decision=reported.append)
    assert reported == night.decisions


def test_ungated_selection_picks_the_best_score_whether_certified_or_not(runner):
    ungated = NightRunner(model_seeds=6, gated=False)
    night = ungated.run(seed=1)
    for decision in night.decisions:
        if decision.chosen == PROTECTED_WAIT.option_id:
            continue
        assert decision.score == pytest.approx(max(a.score for a in decision.assessments))


def test_robust_rule_night_records_raw_scores_and_wait_threshold():
    night = NightRunner(model_seeds=6, selection_rule="robust_raw").run(seed=0)

    for decision in night.decisions:
        assert decision.selection_rule == "robust_raw"
        for assessment in decision.assessments:
            # mean_raw_r - mean_baseline_r = mean_delta_r
            assert assessment.mean_raw_r - assessment.mean_baseline_r == pytest.approx(
                assessment.mean_delta_r
            )
            # coordinate-wise:
            # mean_raw_n[i] - mean_baseline_n[i] = mean_delta_n[i]
            assert np.allclose(
                np.asarray(assessment.mean_raw_n) - np.asarray(assessment.mean_baseline_n),
                np.asarray(assessment.mean_delta_n),
            )
            assert assessment.robust_score == pytest.approx(
                robust_raw_score(
                    assessment.mean_raw_r,
                    assessment.mean_raw_n,
                    decision.support_values,
                )
            )
            assert assessment.baseline_robust_score == pytest.approx(
                robust_raw_score(
                    assessment.mean_baseline_r,
                    assessment.mean_baseline_n,
                    decision.support_values,
                )
            )

        if decision.chosen == PROTECTED_WAIT.option_id:
            admitted = [a for a in decision.assessments if a.gate is not None]
            if admitted:
                waiting_assessment = admitted[0]
                maximum = max(a.robust_score for a in admitted)
                # A protected wait is justified when every admitted robust score
                # is at or below its same-baseline robust score.
                assert maximum <= waiting_assessment.baseline_robust_score
            continue

        admitted = [a for a in decision.assessments if a.gate is not None]
        chosen = next(a for a in admitted if a.option_id == decision.chosen)
        maximum = max(a.robust_score for a in admitted)
        # A robust choice must strictly beat its own baseline robust raw score.
        assert chosen.robust_score == pytest.approx(maximum)
        assert chosen.robust_score > chosen.baseline_robust_score
        assert decision.score == pytest.approx(chosen.robust_score)


def test_decisions_are_made_in_the_partition_of_their_state(raid_night):
    from demo.run_village_night import SCENARIOS

    assert raid_night.decisions[0].partition == partition_of(SCENARIOS["raid_at_dusk"]()) == "raid"


def test_too_few_model_seeds_are_rejected():
    with pytest.raises(ValueError, match="model_seeds"):
        NightRunner(model_seeds=1)


def test_runtime_certificates_can_be_recomputed_from_the_decision_evidence(raid_night):
    from collections import defaultdict

    from certification.statistical_gate import gate_statistics

    pairs = defaultdict(list)
    for record in raid_night.evidence:
        pairs[record["skill_id"]].append(record)
    assert raid_night.certificates
    for cert in raid_night.certificates:
        records = pairs[cert.skill_id]
        stats = gate_statistics(
            [r["delta"]["payoff"] for r in records],
            [r["delta"]["motives"] for r in records],
            cert.confidence_level,
        )
        assert stats.n == cert.n_rollouts
        assert stats.lower_bound == pytest.approx(cert.lower_bound)
        assert np.allclose(stats.mean_delta_n, cert.delta_n)


def test_every_night_runs_to_sunrise_unless_the_player_dies(raid_night):
    final = raid_night.final_state
    assert final.world_tick >= 23000 or final.player_health <= 0.0 or final.task_status == "failed"


def test_the_night_report_compares_policies_at_sunrise(tmp_path):
    from demo.run_village_night import POLICIES, SCENARIOS, run_comparison

    store_file = tmp_path / "weight_store.json"
    out = run_comparison(nights=1, report_dir=tmp_path, model_seeds=3, mdn_checkpoint=None,
                         weight_store=store_file, verbose=False)
    report = out["report"]
    assert report["mdn_fallback"]
    assert report["weight_store"] == str(store_file) and report["weight_store_sha256_before"] is None
    assert store_file.exists()
    assert set(report["scenarios"]) == set(SCENARIOS)
    for scenario in SCENARIOS:
        assert set(report["scenarios"][scenario]) == set(POLICIES)
        assert report["scenarios"][scenario]["wait"]["delivered_rate"] == 0.0
        for name in ("night_{}.json", "night_{}_certificates.metta", "night_{}_evidence.jsonl"):
            assert (tmp_path / name.format(scenario)).stat().st_size > 0
    for scenario in SCENARIOS:
        cells = report["scenarios"][scenario]
        assert cells["ungated"]["gate_changed_decisions"] == 0
        assert cells["ungated_mdn"]["gate_changed_decisions"] == 0
        assert set(report["gate_comparison"][scenario]) == {"subrep", "subrep_mdn"}
        for policy in POLICIES:
            assert 0 <= cells[policy]["gate_changed_decisions"] <= cells[policy]["decisions"]
        assert cells["subrep"]["decisions"] > 0 and cells["subrep_mdn"]["decisions"] > 0
    markdown = out["report_md"].read_text(encoding="utf-8")
    assert "First SubRep night" in markdown and "Ungated pick" in markdown and "Gate changed" in markdown
    for scenario in SCENARIOS:
        # Without an MDN checkpoint every policy certifies over the full simplex.
        for policy in POLICIES:
            cell = report["scenarios"][scenario][policy]
            assert cell["regional_certificates"] == 0 <= cell["certificates"]
        assert report["scenarios"][scenario]["subrep"]["certificates"] > 0
    assert "Regional certificates" in markdown and "Weights over" in markdown


def test_the_walkthrough_starts_at_dusk_with_a_patrol_and_no_raid():
    from demo.run_village_night import PATROL_SIZE, SCENARIOS

    start = SCENARIOS["patrol_at_dusk"]()
    assert partition_of(start) == "dusk"
    assert start.hostiles == PATROL_SIZE and not start.raid_active and not start.bad_omen
    assert SCENARIOS["patrol_at_dusk"]() == start


def _decision(assessments, chosen):
    from village_sim.night import Assessment, Decision

    return Decision(
        index=0, world_tick=12000, partition="dusk", weight_source="scenario", weights=(1 / 6,) * 6,
        support_values=None, chosen=chosen, score=None, steps=1, payoff=0.0, events=(),
        phi_before=(0.0,) * 6, phi_after=(0.0,) * 6,
        assessments=tuple(
            Assessment(option_id=o, gate=g, mean_delta_r=0.0, mean_delta_n=(0.0,) * 6, lower_bound=0.0,
                       mean_option_steps=1.0,
                       score=score,
                       mean_raw_r=0.0, mean_raw_n=(0.0,) * 6,
                       mean_baseline_r=0.0, mean_baseline_n=(0.0,) * 6,
                       robust_score=0.0, baseline_robust_score=0.0,
                       )
            for o, g, score in assessments
        ),
    )


def test_the_harder_scenarios_start_where_their_names_say():
    from demo.run_village_night import (
        HARD_SCENARIOS, LATE_NIGHT_TICK, NIGHT_HORDE, PATROL_SIZE, SCENARIOS, WOUNDED_HEALTH,
    )

    assert not set(HARD_SCENARIOS) & set(SCENARIOS)
    wounded = HARD_SCENARIOS["wounded_at_dusk"]()
    assert partition_of(wounded) == "dusk" and wounded.player_health == WOUNDED_HEALTH and wounded.hostiles == 0
    patrol = HARD_SCENARIOS["wounded_patrol_at_dusk"]()
    assert partition_of(patrol) == "dusk" and patrol.player_health == WOUNDED_HEALTH
    assert patrol.hostiles == PATROL_SIZE
    late = HARD_SCENARIOS["late_night_attack"]()
    assert partition_of(late) == "night_attack" and late.world_tick == LATE_NIGHT_TICK
    assert late.hostiles == NIGHT_HORDE and late.player_health == dusk_state().player_health
    late_wounded = HARD_SCENARIOS["late_night_wounded"]()
    assert partition_of(late_wounded) == "night_attack" and late_wounded.player_health == WOUNDED_HEALTH
    for make_start in HARD_SCENARIOS.values():
        assert make_start() == make_start() and not make_start().raid_active


def test_the_summary_counts_player_deaths():
    from types import SimpleNamespace

    from demo.run_village_night import _summarise

    dead = dusk_state()
    dead.player_health = 0.0
    nights = [SimpleNamespace(final_state=state, task_status="failed", casualties=0, decisions=[], certificates=[])
              for state in (dead, dusk_state())]
    assert _summarise(nights)["player_deaths"] == 1


def test_the_gate_comparison_pairs_each_gated_policy_with_its_ungated_twin():
    from demo.run_village_night import gate_comparison

    def cell(delivered, casualties, deaths, changed=0, decisions=10):
        return {"delivered_rate": delivered, "mean_casualties": casualties, "player_deaths": deaths,
                "gate_changed_decisions": changed, "decisions": decisions}

    cells = {"subrep": cell(0.9, 0.1, 0, changed=3), "ungated": cell(0.8, 0.2, 2),
             "subrep_mdn": cell(1.0, 0.0, 0), "ungated_mdn": cell(1.0, 0.0, 1)}
    comparison = gate_comparison(cells)
    assert comparison["subrep"] == {"ungated": "ungated", "delivered_rate": (0.9, 0.8),
                                    "mean_casualties": (0.1, 0.2), "player_deaths": (0, 2),
                                    "gate_changed_decisions": 3, "decisions": 10}
    assert comparison["subrep_mdn"]["ungated"] == "ungated_mdn"
    assert comparison["subrep_mdn"]["player_deaths"] == (0, 1)


def test_a_comparison_runs_only_the_chosen_scenarios(tmp_path):
    from demo.run_village_night import POLICIES, run_comparison

    out = run_comparison(nights=1, report_dir=tmp_path, model_seeds=3, mdn_checkpoint=None,
                         scenarios=("late_night_wounded",), verbose=False)
    report = out["report"]
    assert list(report["scenarios"]) == ["late_night_wounded"] == list(report["gate_comparison"])
    assert set(report["scenarios"]["late_night_wounded"]) == set(POLICIES)
    markdown = out["report_md"].read_text(encoding="utf-8")
    assert "## Scenario: late_night_wounded" in markdown and "Gates on vs off, same seeds" in markdown
    assert "Player deaths" in markdown


@pytest.mark.parametrize("scenarios", [(), ("no_such_night",), ("calm_dusk", "no_such_night")])
def test_unknown_or_empty_scenario_choices_are_rejected(tmp_path, scenarios):
    from demo.run_village_night import run_comparison

    with pytest.raises(ValueError, match="scenarios must be"):
        run_comparison(nights=1, report_dir=tmp_path, model_seeds=3, mdn_checkpoint=None,
                       scenarios=scenarios, verbose=False)


def test_the_timeline_says_which_weightings_each_decision_was_certified_over():
    from types import SimpleNamespace

    from dataclasses import replace

    from demo.run_village_night import _timeline_markdown, weights_over

    full = _decision([("safe_v1", "CDS", 0.2)], chosen="safe_v1")
    regional = replace(full, support_values=(0.4,) * 6)
    assert weights_over(full.support_values) == "full simplex"
    assert weights_over(regional.support_values) == "regional W_x"
    header, _, full_row, regional_row = _timeline_markdown(SimpleNamespace(decisions=[full, regional]))
    assert header.split(" | ")[5] == "Weights over"
    assert full_row.split(" | ")[5] == "full simplex" and regional_row.split(" | ")[5] == "regional W_x"


def test_the_summary_counts_regional_certificates():
    from types import SimpleNamespace

    from demo.run_village_night import _summarise

    night = SimpleNamespace(
        final_state=dusk_state(), task_status="delivered", casualties=0, decisions=[],
        certificates=[SimpleNamespace(weight_region_type=t) for t in ("MDN_WX", "MDN_WX", "FULL_SIMPLEX")],
    )
    summary = _summarise([night])
    assert summary["certificates"] == 3 and summary["regional_certificates"] == 2


def test_the_report_names_the_admitting_gate_and_the_ungated_pick():
    from demo.run_village_night import _chosen_gate, _ungated_choice

    decision = _decision([("risky_v1", None, 0.5), ("safe_v1", "PDS", 0.2)], chosen="safe_v1")
    assert _ungated_choice(decision) == "risky_v1"
    assert _chosen_gate(decision) == "PDS"
    waiting = _decision([("risky_v1", None, -0.1)], chosen="protected_wait_v1")
    assert _ungated_choice(waiting) == "protected_wait_v1"
    assert _chosen_gate(waiting) == ""


def test_training_the_village_mdn_saves_a_checkpoint_and_manifest(tmp_path):
    from demo.train_village_mdn import train
    from village_sim.weights import MDNWeights

    out = train(tmp_path / "village_mdn.pth", epochs=50, verbose=False)
    assert MDNWeights.load(out["checkpoint"])
    manifest = json.loads(out["manifest_path"].read_text(encoding="utf-8"))
    assert manifest["held_out"]["feasible_region_rate"] == 1.0
    assert set(manifest["thresholds"]) == {"max_mean_weight_error", "max_weight_error"}
    assert isinstance(manifest["passed"], bool)


def _scripted_pairs(threshold_by_option):
    """A fake evaluate_option: each option's deltas clear ``threshold`` at 95% but not at 97.5%."""
    from types import SimpleNamespace

    from certification.statistical_gate import gate_statistics

    def evaluate(model, option, state, seeds, gamma):
        threshold = threshold_by_option[option.option_id]
        noise = np.random.default_rng(len(option.option_id)).normal(0.0, 0.3, len(seeds))
        if threshold is None:
            delta_r = 1.0 + 0.01 * noise
        else:
            zeros = np.zeros((len(seeds), 6))
            b95 = gate_statistics(noise, zeros, 0.95).lower_bound
            b975 = gate_statistics(noise, zeros, 0.975).lower_bound
            delta_r = noise + threshold - (b95 + b975) / 2.0
        return [
            SimpleNamespace(
                delta_r=float(r),
                delta_n=np.zeros(6),
                candidate=SimpleNamespace(
                    payoff=float(r),
                    motives=(0.0,) * 6,
                    option_steps=5,
                ),
                baseline=SimpleNamespace(payoff=0.0, motives=(0.0,) * 6),
                to_dict=lambda: {},
            )
            for r in delta_r
        ]

    return evaluate


@pytest.mark.parametrize("partner, expected", [
    ("strong", {"torch_corridor_v1": ("PDS", 0.95), "iron_golem_spawn_v1": ("CDS", 0.975)}),
    ("borderline", {"torch_corridor_v1": (None, 0.975), "iron_golem_spawn_v1": (None, 0.975)}),
])
def test_a_decision_gates_its_options_as_one_holm_family(monkeypatch, partner, expected):
    import village_sim.night as night
    from village_sim.options import IRON_GOLEM_SPAWN, TORCH_CORRIDOR
    from village_sim.weights import ScenarioWeights

    epsilon = 0.10
    golem = None if partner == "strong" else -epsilon
    monkeypatch.setattr(night, "evaluate_option", _scripted_pairs({
        TORCH_CORRIDOR.option_id: -epsilon, IRON_GOLEM_SPAWN.option_id: golem,
    }))
    state, view = dusk_state(), ScenarioWeights()(dusk_state())
    alone, _, _ = NightRunner(options=[TORCH_CORRIDOR], model_seeds=30, epsilon=epsilon).assess(
        state, view, "holm", "2026-12-04T00:00:00+00:00",
    )
    assert alone[0].gate == "PDS"

    runner = NightRunner(options=[TORCH_CORRIDOR, IRON_GOLEM_SPAWN], model_seeds=30, epsilon=epsilon)
    assessments, certificates, _ = runner.assess(state, view, "holm", "2026-12-04T00:00:00+00:00")
    assert {a.option_id: a.gate for a in assessments} == {k: gate for k, (gate, _) in expected.items()}
    levels = {cert.skill_id.split("@")[0]: cert.confidence_level for cert in certificates}
    assert levels == pytest.approx({k: level for k, (gate, level) in expected.items() if gate is not None})


def _pairs_that_fail_pds_but_pass_cvar(model, option, state, seeds, gamma):
    """Paired outcomes that hurt motive 5 badly, which the MDN rarely weights."""
    from types import SimpleNamespace

    pairs = []
    for i, _ in enumerate(seeds):
        delta_n = np.array([0.3, 0.3, 0.3, 0.3, -0.8, 0.3]) + 0.001 * (i % 3)
        pairs.append(SimpleNamespace(
            delta_r=0.0,
            delta_n=delta_n,
            candidate=SimpleNamespace(
                payoff=0.0,
                motives=tuple(float(v) for v in delta_n),
                option_steps=5,
            ),
            baseline=SimpleNamespace(payoff=0.0, motives=(0.0,) * 6),
            to_dict=lambda delta_n=delta_n: {"delta_n": delta_n.tolist()},
        ))
    return pairs


def _mdn_view():
    from village_sim.weights import WeightView

    alpha = np.array([50.0, 50.0, 50.0, 50.0, 1.0, 50.0])
    return WeightView(
        source="mdn", weights=alpha / alpha.sum(), support_values=np.full(6, 0.5),
        alpha=alpha, context=np.zeros(4),
    )


def test_an_option_that_fails_pds_is_admitted_by_the_paper_cvar_gate(monkeypatch):
    import village_sim.night as night
    from village_sim.options import TORCH_CORRIDOR

    monkeypatch.setattr(night, "evaluate_option", _pairs_that_fail_pds_but_pass_cvar)
    runner = NightRunner(options=[TORCH_CORRIDOR], model_seeds=30)
    view = _mdn_view()
    assessments, certificates, _ = runner.assess(
        dusk_state(), view, "cvar-test", "2026-12-04T00:00:00+00:00", cvar_seed=3,
    )

    (assessment,) = assessments
    (cert,) = certificates
    assert assessment.lower_bound < -runner.epsilon
    assert assessment.gate == "CVAR" and assessment.cvar == cert.cvar_value >= 0.0
    assert cert.gate_type == "CVAR" and cert.lower_bound is None
    assert (cert.cvar_level, cert.cvar_seed, len(cert.cvar_outcomes)) == (night.CVAR_LEVEL, 3, 30)
    assert runner.select(certificates, view, assessments) == (TORCH_CORRIDOR.option_id, assessment.score)


def test_the_cvar_gate_needs_at_least_thirty_pairs(monkeypatch):
    import village_sim.night as night
    from village_sim.options import TORCH_CORRIDOR

    monkeypatch.setattr(night, "evaluate_option", _pairs_that_fail_pds_but_pass_cvar)
    runner = NightRunner(options=[TORCH_CORRIDOR], model_seeds=night.MIN_CVAR_ROLLOUTS - 1)
    assessments, certificates, _ = runner.assess(
        dusk_state(), _mdn_view(), "cvar-test", "2026-12-04T00:00:00+00:00",
    )
    assert assessments[0].gate is None and assessments[0].cvar >= 0.0
    assert certificates == []


def _region_view(support_values):
    from village_sim.weights import WeightView

    weights = np.array([0.2, 0.25, 0.2, 0.15, 0.1, 0.1])
    return WeightView(source="mdn", weights=weights, support_values=np.asarray(support_values, dtype=np.float64))


def test_a_stored_region_only_grows_within_its_partition(tmp_path):
    from utils.weight_set_store import WeightSetStore
    from village_sim.night import partition_context

    store = WeightSetStore(num_objectives=6)
    runner = NightRunner(options=(), weight_store=store)
    dusk = dusk_state()
    wide = [0.5, 0.3, 0.3, 0.3, 0.1, 0.1]
    narrow = [0.2, 0.5, 0.2, 0.2, 0.1, 0.1]

    assert np.allclose(runner.grow_region(dusk, _region_view(wide)).support_values, wide)
    merged = runner.grow_region(dusk, _region_view(narrow)).support_values
    assert np.allclose(merged, np.maximum(wide, narrow), atol=1e-7)
    vertices = store.total_vertex_count()
    assert np.allclose(runner.grow_region(dusk, _region_view(narrow)).support_values, merged)
    assert store.total_vertex_count() == vertices

    store.save(tmp_path / "store.json")
    reloaded = WeightSetStore.load(tmp_path / "store.json")
    assert np.allclose(reloaded.get_support_values(partition_context(dusk)), merged, atol=1e-7)


def test_without_a_store_or_a_region_the_weights_are_left_as_they_are():
    from utils.weight_set_store import WeightSetStore
    from village_sim.weights import WeightView

    view = _region_view([0.5, 0.3, 0.3, 0.3, 0.1, 0.1])
    assert NightRunner(options=()).grow_region(dusk_state(), view) is view
    schedule = WeightView(source="scenario", weights=view.weights)
    stored = NightRunner(options=(), weight_store=WeightSetStore(num_objectives=6))
    assert stored.grow_region(dusk_state(), schedule) is schedule
    with pytest.raises(ValueError):
        NightRunner(weight_store=WeightSetStore(num_objectives=2))


class _SnapshotWorld:
    """A world that, like the real server, restores a saved snapshot and refuses a state."""

    SNAPSHOTS = {"dusk_v2": dusk_state}

    def __init__(self):
        from village_sim.env import VillageEnv

        self.env = VillageEnv()
        self.resets = []

    @property
    def metadata(self):
        return self.env.metadata

    @property
    def mission(self):
        return self.env.mission

    @property
    def state(self):
        return self.env.state

    def reset(self, seed=None, options=None):
        if not options or "state" in options:
            raise ValueError("this world only restores snapshots")
        self.resets.append(options["snapshot_id"])
        return self.env.reset(seed=seed, options={"state": self.SNAPSHOTS[options["snapshot_id"]]()})

    def step(self, action):
        return self.env.step(action)

    def close(self):
        pass


def test_a_night_runs_unchanged_in_a_world_that_restores_snapshots():
    runner = NightRunner(model_seeds=3)
    world = _SnapshotWorld()
    real = runner.run(seed=2, world=world, reset_options={"snapshot_id": "dusk_v2"})
    simulated = runner.run(seed=2, start=dusk_state())
    assert world.resets == ["dusk_v2"]
    assert [(d.chosen, d.steps, d.events) for d in real.decisions] ==         [(d.chosen, d.steps, d.events) for d in simulated.decisions]
    assert real.final_state == simulated.final_state


def test_a_night_refuses_a_start_state_together_with_reset_options():
    with pytest.raises(ValueError, match="not both"):
        NightRunner(model_seeds=3).run(seed=0, start=dusk_state(), reset_options={"snapshot_id": "dusk_v2"})
