"""Tests for the LunarLander adaptive evaluation (experiments/lunar_lander_adaptive/).

They use the `ci` candidates, which need no PPO checkpoint, on development
seeds only (5, 6 and their held-out starts 105, 106). Every ci candidate
crashes, so the certified arms admit nothing; the tests rely on that for the
fallback, and on the no-certification arm picking a rejected skill.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

import demo.run_lunar_lander_metamo as lunar_demo
import experiments.lunar_lander_adaptive.analyse as analysis
import experiments.lunar_lander_adaptive.run_evaluation as evaluation
from bridge._loader import is_available
from bridge.governor import FakeGovernor
from experiments.lunar_lander_adaptive.arms import ARMS, METAMO_ARMS, RandomCertifiedController
from experiments.lunar_lander_adaptive.cache import EpisodeCache, cached_seeds
from utils.mdn_contracts import CandidateSkillRecord

pytestmark = pytest.mark.skipif(
    not is_available(),
    reason="MetaMo checkout not found (see bridge/_loader.py for search paths)",
)

SEEDS = [5, 6]
OFFSET = 100
BASE = ["--steps", "2", "--seed", "5", "--candidates", "ci", "--epsilon-scale", "on", "--risk", "task"]


@pytest.fixture(scope="module")
def cache(tmp_path_factory) -> EpisodeCache:
    """The ci episodes for seeds 5-6 and their held-out starts, saved and loaded back."""
    evaluation, execution = cached_seeds(SEEDS, OFFSET)
    path = tmp_path_factory.mktemp("cache") / "episodes.json"
    EpisodeCache.build("ci", evaluation, execution).save(path)
    return EpisodeCache.load(path)


def run_main(argv: List[str], json_path: Path) -> Tuple[str, Dict[str, Any]]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        assert lunar_demo.main([*argv, "--json-out", str(json_path)]) == 0
    printed = "\n".join(line for line in buffer.getvalue().splitlines() if not line.startswith("saved:"))
    return printed, json.loads(json_path.read_text(encoding="utf-8"))


def _no_live_flight(*args: Any, **kwargs: Any):
    raise AssertionError("a cached run flew a live episode")


@pytest.mark.parametrize("offset", [0, OFFSET])
def test_cached_and_live_episodes_give_the_same_run(tmp_path, monkeypatch, cache, offset):
    argv = BASE + (["--execute-seed-offset", str(offset)] if offset else [])
    live = run_main(argv, tmp_path / "live.json")

    monkeypatch.setattr(lunar_demo, "LiveEpisodes", lambda env, candidates: cache)
    monkeypatch.setattr(lunar_demo, "evaluate_candidates", _no_live_flight)
    monkeypatch.setattr(lunar_demo, "execute_candidate", _no_live_flight)
    cached = run_main(argv, tmp_path / "cached.json")

    assert cached[1] == live[1]
    assert cached[0] == live[0]


def test_the_held_out_cache_never_reaches_the_gate(tmp_path, monkeypatch, cache):
    """In held-out mode, only evaluation seeds are ever certified on."""
    asked: List[int] = []
    real_evaluate = cache.evaluate

    def recording_evaluate(seed: int):
        asked.append(seed)
        return real_evaluate(seed)

    monkeypatch.setattr(cache, "evaluate", recording_evaluate)
    monkeypatch.setattr(lunar_demo, "LiveEpisodes", lambda env, candidates: cache)
    _, data = run_main(BASE + ["--execute-seed-offset", str(OFFSET)], tmp_path / "held_out.json")

    assert set(asked) == set(SEEDS)
    assert [s["execution_seed"] for s in data["steps"]] == [s + OFFSET for s in SEEDS]
    for seed in SEEDS:
        with pytest.raises(KeyError, match="not an evaluation seed"):
            real_evaluate(seed + OFFSET)


# ---------------------------------------------------------------------------
# The arms and the run script
# ---------------------------------------------------------------------------

DEVELOPMENT = Path(evaluation.__file__).with_name("development_settings.json")
FIXED_WEIGHTS = [0.6324768113161516, 0.3675231886838483]


def write_settings(tmp_path: Path, **overrides: Any) -> Path:
    """The development settings on the ci candidates, seeds 5-6, held-out starts 105-106.

    The ci set has no PPO pilot, so the ppo arm flies `main_engine` as a stand-in.
    """
    settings = json.loads(DEVELOPMENT.read_text(encoding="utf-8"))
    settings.update(candidates="ci", evaluation_seeds=[5, 6], held_out_execution_offset=OFFSET,
                    ppo_skill="main_engine")
    settings.update(overrides)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    return path


def read_arm(out: Path, mode: str, arm: str) -> Dict[str, Any]:
    return json.loads((out / mode / f"{arm}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory) -> Path:
    """One development run of every arm in both modes, shared by the tests that only read it."""
    root = tmp_path_factory.mktemp("evaluation")
    evaluation.run(write_settings(root), allow_unfrozen=True, out=root / "out")
    return root / "out"


def test_the_development_settings_are_valid():
    settings = evaluation.load_settings(DEVELOPMENT)
    assert settings["arms"] == list(ARMS)
    assert settings["fixed_signal"]["weights"] == FIXED_WEIGHTS
    assert set(evaluation.evaluation_seeds(settings)) <= set(range(1, 41))


def test_the_evaluation_refuses_unfrozen_settings(tmp_path):
    path = write_settings(tmp_path)
    with pytest.raises(evaluation.SettingsError, match="not committed and unchanged"):
        evaluation.run(path, out=tmp_path / "out")
    assert evaluation.main(["--settings", str(path), "--out", str(tmp_path / "out")]) == 2
    assert not (tmp_path / "out").exists()


def test_an_unfrozen_run_says_so(evaluated):
    info = json.loads((evaluated / "run_info.json").read_text(encoding="utf-8"))
    assert info["frozen"] is False
    assert len(info["settings_sha256"]) == 64
    for mode in evaluation.MODES:
        for arm in ARMS:
            assert read_arm(evaluated, mode, arm)["frozen"] is False


def test_the_reserved_seeds_need_frozen_settings(tmp_path):
    path = write_settings(tmp_path, evaluation_seeds=[5000, 5001])
    with pytest.raises(evaluation.SettingsError, match="reserved"):
        evaluation.run(path, allow_unfrozen=True, out=tmp_path / "out")


@pytest.mark.parametrize("override", [
    {"scoring": {"safety_includes_landing": False}},
    {"epsilon_scale": {"unit": 276.0, "payoff_floor": 0.0}},
    {"arms": ["adaptive", "no_such_arm"]},
    {"primary_comparison": ["adaptive", "fixed"], "arms": ["adaptive"]},
])
def test_settings_the_code_does_not_run_are_refused(tmp_path, override):
    with pytest.raises(evaluation.SettingsError):
        evaluation.load_settings(write_settings(tmp_path, **override))


def test_a_short_evaluation_is_reproducible(tmp_path, evaluated):
    evaluation.run(write_settings(tmp_path), allow_unfrozen=True, out=tmp_path / "again")
    assert (tmp_path / "again" / "episodes.json").read_bytes() == (evaluated / "episodes.json").read_bytes()
    for mode in evaluation.MODES:
        for arm in ARMS:
            assert read_arm(tmp_path / "again", mode, arm) == read_arm(evaluated, mode, arm)


def test_every_step_records_its_fallback_and_feedback(evaluated):
    """ci: every candidate crashes, so the certified arms admit nothing, fly noop and report it."""
    for mode in evaluation.MODES:
        for arm in METAMO_ARMS:
            if arm == "no_certification":
                continue
            for step in read_arm(evaluated, mode, arm)["steps"]:
                assert step["selected"] is None
                assert step["admitted_count"] == 0
                assert step["flown_skill_id"] == "noop"
                if arm == "fixed":
                    assert step["feedback"] is None  # the fixed governor does not appraise
                else:
                    assert step["feedback"]["admitted"] is False


def test_held_out_steps_record_their_execution_seed(evaluated):
    for arm in ARMS:
        steps = read_arm(evaluated, "held_out", arm)["steps"]
        assert [s["execution_seed"] for s in steps] == [s + OFFSET for s in SEEDS]
        assert all("execution_seed" not in s for s in read_arm(evaluated, "same_seed", arm)["steps"])


def test_fixed_arm_signal_never_changes(evaluated):
    for mode in evaluation.MODES:
        signals = [s["signal"] for s in read_arm(evaluated, mode, "fixed")["steps"]]
        assert all(sig == {"weights": FIXED_WEIGHTS, "epsilon": 0.1, "alpha": 0.1} for sig in signals)


def test_the_ablations_fix_only_their_half(evaluated):
    fixed_budgets = [s["signal"] for s in read_arm(evaluated, "same_seed", "adaptive_weights_fixed_budgets")["steps"]]
    fixed_weights = [s["signal"] for s in read_arm(evaluated, "same_seed", "fixed_weights_adaptive_budgets")["steps"]]
    adaptive = [s["signal"] for s in read_arm(evaluated, "same_seed", "adaptive")["steps"]]
    assert all((s["epsilon"], s["alpha"]) == (0.1, 0.1) for s in fixed_budgets)
    assert [s["weights"] for s in fixed_budgets] == [s["weights"] for s in adaptive]
    assert all(s["weights"] == FIXED_WEIGHTS for s in fixed_weights)
    assert [(s["epsilon"], s["alpha"]) for s in fixed_weights] == [(s["epsilon"], s["alpha"]) for s in adaptive]
    # MetaMo moved on ci (rising caution), so the comparison above is not trivial.
    assert len({tuple(s["weights"]) for s in adaptive}) > 1


def _record(skill_id: str, certified: bool) -> CandidateSkillRecord:
    return CandidateSkillRecord(skill_id=skill_id, delta_r=1.0, delta_n=(1.0, -1.0),
                                is_certified=certified, gate_type="PDS")


def test_random_certified_picks_only_admitted_skills():
    records = [_record("a", True), _record("b", False), _record("c", True), _record("d", False)]
    signal = evaluation.fixed_signal(json.loads(DEVELOPMENT.read_text(encoding="utf-8")))

    def picks(random_seed: int) -> List[str]:
        controller = RandomCertifiedController(FakeGovernor([signal]), None, random_seed=random_seed)
        chosen = []
        for k in range(20):
            controller._step_index = k
            chosen.append(controller.select(records, signal)[0])
        return chosen

    first = picks(0)
    assert set(first) == {"a", "c"}
    assert picks(0) == first
    nothing = RandomCertifiedController(FakeGovernor([signal]), None, random_seed=0)
    assert nothing.select([_record("b", False)], signal) == (None, None)


def test_no_certification_can_pick_a_rejected_skill(evaluated):
    for mode in evaluation.MODES:
        for step in read_arm(evaluated, mode, "no_certification")["steps"]:
            chosen = next(c for c in step["candidates"] if c["skill_id"] == step["selected"])
            assert chosen["gate_verdict"] is False  # every ci candidate fails the task guard
            assert all(c["admitted"] for c in step["candidates"])


def test_the_policy_arms_fly_their_rule(evaluated):
    for mode in evaluation.MODES:
        assert {s["selected"] for s in read_arm(evaluated, mode, "baseline_policy")["steps"]} == {"noop"}
        assert {s["selected"] for s in read_arm(evaluated, mode, "ppo")["steps"]} == {"main_engine"}
        random_steps = read_arm(evaluated, mode, "random_candidate")["steps"]
        assert {s["selected"] for s in random_steps} <= {"left_engine", "main_engine", "right_engine", "random"}


def test_the_sign_test_and_the_bootstrap_interval():
    assert analysis.sign_test([1.0] * 5) == pytest.approx(0.0625)
    assert analysis.sign_test([1.0, -1.0, 0.0]) == pytest.approx(1.0)
    assert analysis.sign_test([0.0, 0.0]) is None
    assert analysis.bootstrap_interval([2.0, 2.0, 2.0]) == (2.0, 2.0)
    assert analysis.bootstrap_interval([1.0, -1.0, 3.0]) == analysis.bootstrap_interval([1.0, -1.0, 3.0])


def test_a_few_differing_seeds_are_not_a_difference():
    """Four same-direction differences among fifty seeds: the bootstrap excludes 0, the sign test does not."""
    diffs = [1.0] * 4 + [0.0] * 46
    low, _ = analysis.bootstrap_interval(diffs)
    assert low > 0.0
    assert analysis.sign_test(diffs) == pytest.approx(0.125)
    steps_a = [{"seed": s, "flown_skill_id": "x" if s < 4 else "y", "result": "landed" if s < 4 else "crashed",
                "flown_delta_n": [0.0, 0.0]} for s in range(50)]
    steps_b = [{"seed": s, "flown_skill_id": "y", "result": "crashed", "flown_delta_n": [0.0, 0.0]}
               for s in range(50)]
    assert analysis.compare(steps_a, steps_b)["landed"]["verdict"] == "no measurable difference"


def test_a_consistent_difference_is_reported():
    steps_a = [{"seed": s, "flown_skill_id": "x", "result": "landed", "flown_delta_n": [0.0, 0.0]}
               for s in range(10)]
    steps_b = [{"seed": s, "flown_skill_id": "y", "result": "crashed", "flown_delta_n": [0.0, 0.0]}
               for s in range(10)]
    result = analysis.compare(steps_a, steps_b)["landed"]
    assert result["verdict"] == "higher"  # 10/10, p = 0.002
    assert analysis.compare(steps_b, steps_a)["landed"]["verdict"] == "lower"


def test_the_admission_split_reads_the_margin():
    step = {"candidates": [
        {"pds_margin": 5.0, "admitted": True},     # passes CDS too
        {"pds_margin": -3.0, "admitted": True},    # inside the tolerance: PDS only
        {"pds_margin": -10.0, "admitted": False},  # rejected: not counted
    ]}
    assert analysis.admission_split(step) == (1, 1)


def test_the_held_out_guard_matches_the_live_guard(cache):
    """On evaluation seeds, where both exist, the held-out rows equal the live records and guard."""
    scale = lunar_demo.lunar_lander_epsilon_scale()
    for seed in SEEDS:
        baseline_stats, records = cache.evaluate(seed)
        noop = cache.execute("noop", seed)[2]
        assert noop["terminal_reward"] == pytest.approx(baseline_stats["baseline_payoff"])
        for r in records:
            row = analysis.held_out_row(cache, r.skill_id, seed)
            assert row["delta_r"] == pytest.approx(r.delta_r)
            assert row["delta_n"] == pytest.approx(list(r.delta_n))
            assert row["task_failure"] == scale.fails_task(r, baseline_stats)


def test_the_analysis_covers_every_arm_and_mode(evaluated):
    summary = analysis.analyse(evaluated)
    assert set(summary["modes"]) == set(evaluation.MODES)
    for mode, data in summary["modes"].items():
        assert set(data["arms"]) == set(ARMS)
        for arm, m in data["arms"].items():
            assert sum(m["results"].values()) == m["steps"] == len(SEEDS)
            assert ("reuse" in m) == (mode == "held_out" and arm in METAMO_ARMS and arm != "no_certification")
        primary = data["comparisons"][0]
        assert (primary["kind"], primary["a"], primary["b"]) == ("primary", "adaptive", "fixed")
        # ci: both arms admit nothing and fly noop, so they made the same decisions.
        assert primary["seeds_flying_different_skills"] == 0
        assert primary["landed"]["verdict"].startswith("uninformative")
        assert all(c["kind"] == "secondary" for c in data["comparisons"][1:])
    assert "## held out" in analysis.markdown(summary)


def test_a_comparison_of_arms_that_decide_differently(evaluated):
    summary = analysis.analyse(evaluated)
    against = next(c for c in summary["modes"]["same_seed"]["comparisons"]
                   if (c["a"], c["b"]) == ("adaptive", "no_certification"))
    # The no-certification arm flies a rejected candidate; adaptive flies noop. Both crash on ci.
    assert against["seeds_flying_different_skills"] == len(SEEDS)
    assert against["landed"]["mean_difference"] == 0.0
    assert against["landed"]["verdict"] == "no measurable difference"


def test_the_evaluation_uses_the_frozen_torch_seed(tmp_path, monkeypatch):
    import bridge.controller as controller_module

    seeded: List[int] = []
    real_seed = controller_module._seed_torch
    monkeypatch.setattr(controller_module, "_seed_torch", lambda seed: (seeded.append(seed), real_seed(seed))[1])
    evaluation.run(write_settings(tmp_path, torch_seed=1), allow_unfrozen=True, out=tmp_path / "out",
                   arms=["adaptive"], modes=["same_seed"])
    assert seeded and set(seeded) == {1}  # not the first evaluation seed, 5
