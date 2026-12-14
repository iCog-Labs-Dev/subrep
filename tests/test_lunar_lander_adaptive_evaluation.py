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
import platform
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

import demo.run_lunar_lander_metamo as lunar_demo
import experiments.lunar_lander_adaptive.analyse as analysis
import experiments.lunar_lander_adaptive.provenance as provenance
import experiments.lunar_lander_adaptive.run_evaluation as evaluation
from bridge._loader import is_available
from bridge.governor import FakeGovernor
from experiments.lunar_lander_adaptive.arms import ARMS, FEEDBACK_ARMS, METAMO_ARMS, RandomCertifiedController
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
        assert lunar_demo.main(["--mode", "direct", *argv, "--json-out", str(json_path)]) == 0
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


# ---------------------------------------------------------------------------
# Reusing an episode cache
# ---------------------------------------------------------------------------

def saved_cache(out: Path, cache: EpisodeCache, change=None) -> Path:
    """The fixture's cache, optionally altered, saved where a run in `out` looks for it."""
    data = json.loads(json.dumps(cache.data))
    if change is not None:
        change(data)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "episodes.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def quick_run(tmp_path: Path, out: Path) -> Dict[str, Any]:
    """The primary comparison's two arms in one mode: enough to decide on the cache and to analyse."""
    return evaluation.run(write_settings(tmp_path), allow_unfrozen=True, out=out,
                          arms=["adaptive", "fixed"], modes=["same_seed"])


def test_a_cache_with_a_different_fingerprint_is_rebuilt(tmp_path, cache):
    """A cache flown with another pilot checkpoint is not reused: its flights would differ."""
    out = tmp_path / "out"

    def other_checkpoint(data):
        data["fingerprint"]["pilot_checkpoint"]["sha256"] = "0" * 64

    path = saved_cache(out, cache, other_checkpoint)
    info = quick_run(tmp_path, out)
    assert info["cache"]["reused"] is False
    assert info["cache"]["rebuilt_because"] == ["pilot_checkpoint.sha256 changed"]
    rebuilt = EpisodeCache.load(path)
    assert rebuilt.fingerprint == provenance.flight_fingerprint()
    assert info["cache"]["fingerprint"] == rebuilt.fingerprint


def test_a_matching_cache_is_reused_and_keeps_its_provenance(tmp_path, cache):
    """A reused cache is credited to where it was built, not to the run that reuses it."""
    out = tmp_path / "out"
    elsewhere = {"commit": "f" * 40, "git_status": ["?? built elsewhere"]}

    def built_elsewhere(data):
        data["built_under"] = elsewhere

    path = saved_cache(out, cache, built_elsewhere)
    before = path.read_bytes()
    info = quick_run(tmp_path, out)
    assert info["cache"]["reused"] is True
    assert info["cache"]["rebuilt_because"] == []
    assert info["cache"]["built_under"] == elsewhere
    assert info["commit"] != elsewhere["commit"]
    assert path.read_bytes() == before  # reused as it was, not rewritten
    summary = analysis.analyse(out)
    assert summary["setup"]["cache"]["built_under"] == elsewhere
    assert "the cache was built under commit `ffffffffff`" in analysis.markdown(summary)


def test_an_old_cache_without_a_fingerprint_is_rebuilt(tmp_path, cache):
    """A format-1 cache records no fingerprint: still readable, never reused."""
    out = tmp_path / "out"

    def old_format(data):
        data["format"] = 1
        del data["fingerprint"], data["built_under"]

    path = saved_cache(out, cache, old_format)
    old = EpisodeCache.load(path)
    assert old.evaluate(SEEDS[0])[1]  # readable, so the run that made it can still be analysed
    assert old.mismatches("ci", SEEDS, [s + OFFSET for s in SEEDS]) == [
        "cache format 1 records no flight fingerprint"]
    info = quick_run(tmp_path, out)
    assert info["cache"]["reused"] is False
    assert info["cache"]["rebuilt_because"] == ["cache format 1 records no flight fingerprint"]
    assert EpisodeCache.load(path).format == 2


def test_the_fingerprint_follows_the_checkpoint_and_the_flight_code(tmp_path, monkeypatch):
    base = provenance.flight_fingerprint()
    assert base == provenance.flight_fingerprint()  # stable between calls
    assert set(base["sources"]) == set(provenance.FLIGHT_SOURCES)

    # Another checkpoint, and a missing one: recorded, never a crash.
    checkpoint = tmp_path / "pilot.pt"
    checkpoint.write_bytes(b"one")
    monkeypatch.setattr(provenance, "PILOT_CHECKPOINT", str(checkpoint))
    first = provenance.flight_fingerprint()["pilot_checkpoint"]["sha256"]
    checkpoint.write_bytes(b"two")
    assert provenance.flight_fingerprint()["pilot_checkpoint"]["sha256"] != first
    monkeypatch.setattr(provenance, "PILOT_CHECKPOINT", str(tmp_path / "missing.pt"))
    assert provenance.flight_fingerprint()["pilot_checkpoint"]["sha256"] == provenance.ABSENT

    # A change to any flight source changes the fingerprint.
    source = tmp_path / "rollout.py"
    source.write_text("GAMMA = 1.0\n", encoding="utf-8")
    monkeypatch.setattr(provenance, "FLIGHT_SOURCES", (str(source),))
    before = provenance.flight_fingerprint()
    source.write_text("GAMMA = 0.99\n", encoding="utf-8")
    after = provenance.flight_fingerprint()
    assert provenance.fingerprint_differences(before, after) == [f"sources.{source} changed"]

    # The demo's docstring is not part of any flight.
    monkeypatch.setattr(lunar_demo, "__doc__", "an edited docstring")
    assert provenance.flight_fingerprint() == after

    # Without git, the provenance says so instead of failing.
    def no_git(*args, **kwargs):
        raise OSError("git not installed")

    monkeypatch.setattr(provenance.subprocess, "run", no_git)
    assert provenance.git_state() == {"commit": provenance.UNKNOWN, "git_status": provenance.UNKNOWN}


def test_comparisons_with_metamo_feedback_are_marked_exploratory(evaluated):
    """MetaMo carries each outcome into the next step, so those arms' steps are not independent."""
    assert set(FEEDBACK_ARMS) == set(METAMO_ARMS) - {"fixed"}
    assert analysis.connected_steps("adaptive", "fixed")
    assert analysis.connected_steps("ppo", "random_certified")
    assert not analysis.connected_steps("fixed", "ppo")  # neither feeds outcomes back

    summary = analysis.analyse(evaluated)
    assert summary["statistics_note"] == {"added_after_the_run": True, "text": analysis.STATISTICS_NOTE}
    for data in summary["modes"].values():
        for c in data["comparisons"]:
            assert c["connected_steps"] == c["exploratory"] == analysis.connected_steps(c["a"], c["b"])
        assert all(c["exploratory"] for c in data["comparisons"])  # every one involves a MetaMo arm
        assert "verdict" in data["comparisons"][0]["landed"]  # still computed, now qualified
    text = analysis.markdown(summary)
    assert "**Statistics (added after the run):**" in text
    assert "Verdict, exploratory (landed / fuel)" in text
    assert "- **Primary (adaptive − fixed) (exploratory):**" in text


# ---------------------------------------------------------------------------
# The complete metrics report
# ---------------------------------------------------------------------------

SYNTHETIC_SETTINGS = {"fixed_signal": {"weights": FIXED_WEIGHTS, "epsilon": 0.1, "alpha": 0.1},
                      "cvar_samples": 1000}


def candidate(skill_id: str, delta_r: float, delta_n: Tuple[float, float], admitted: bool,
              task_failure: bool = False, **extra: Any) -> Dict[str, Any]:
    return {"skill_id": skill_id, "delta_r": delta_r, "delta_n": list(delta_n),
            "pds_margin": lunar_demo.pds_margin(delta_r, delta_n), "admitted": admitted,
            "task_failure": task_failure, **extra}


def synthetic_step(candidates: List[Dict[str, Any]], weights: List[float], epsilon: float = 0.1,
                   alpha: float = 0.1, **extra: Any) -> Dict[str, Any]:
    return {"step": 0, "seed": 0, "signal": {"weights": weights, "epsilon": epsilon, "alpha": alpha},
            "candidates": candidates, **extra}


def decisions_of(arm: str, steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    return analysis.decisions(arm, {"steps": steps, "summary": {}}, SYNTHETIC_SETTINGS)


class FakeCache:
    """Flown rows per skill on any start; the noop baseline's payoff sets the task-failure guard."""

    def __init__(self, rows: Dict[str, Tuple[float, Tuple[float, float]]], baseline_payoff: float) -> None:
        self.rows = rows
        self.baseline_payoff = baseline_payoff
        self.data = {"candidate_ids": ["noop", *rows]}

    def execute(self, skill_id: str, seed: int):
        if skill_id == "noop":
            return 0.0, np.zeros(2), {"terminal_reward": self.baseline_payoff}
        delta_r, delta_n = self.rows[skill_id]
        return delta_r, np.asarray(delta_n, dtype=np.float64), {}


def test_the_recomputed_pick_matches_the_recorded_selection(evaluated):
    for mode in evaluation.MODES:
        for arm in analysis.ARGMAX_ARMS:
            for step in read_arm(evaluated, mode, arm)["steps"]:
                assert analysis.best(analysis.own_admitted(step), step["signal"]["weights"]) == step["selected"]
    # Equal scores go to the lower skill id, as in the controller.
    tied = [candidate("b", 1.0, (0.0, 0.0), True), candidate("a", 1.0, (0.0, 0.0), True)]
    assert analysis.best(tied, [0.5, 0.5]) == "a"


def test_a_pick_changed_by_priorities_is_counted():
    # Under the fixed weights (Safety 0.632) b scores higher; under Safety 0.9, a does.
    step = synthetic_step([candidate("a", 300.0, (400.0, -200.0), True),
                           candidate("b", 300.0, (300.0, 0.0), True)], weights=[0.9, 0.1])
    assert analysis.best(step["candidates"], FIXED_WEIGHTS) == "b"
    assert analysis.best(step["candidates"], [0.9, 0.1]) == "a"
    assert decisions_of("adaptive", [step])["picks_changed_by_weights"] == 1
    assert decisions_of("fixed", [step])["picks_changed_by_weights"] is None
    assert decisions_of("random_certified", [step])["picks_changed_by_weights"] is None


def test_admissions_changed_by_epsilon_are_counted():
    # c's margin is -60: inside the tolerance at eps 0.3 (90.27), outside at 0.1 (30.09).
    step = synthetic_step([candidate("c", 50.0, (200.0, -110.0), True),
                           candidate("d", 0.0, (0.0, 0.0), True)], weights=[0.5, 0.5], epsilon=0.3)
    eps = decisions_of("adaptive", [step])["epsilon"]
    assert (eps["admissions_gained"], eps["admissions_lost"], eps["picks_changed"]) == (1, 0, 1)
    assert decisions_of("adaptive_weights_fixed_budgets", [step])["epsilon"] is None
    assert decisions_of("random_certified", [step])["epsilon"]["picks_changed"] is None


def test_a_pick_changed_by_certification_is_counted(evaluated):
    step = synthetic_step([candidate("x", 300.0, (400.0, -50.0), False),
                           candidate("y", 100.0, (50.0, 0.0), True)], weights=[0.5, 0.5])
    assert decisions_of("adaptive", [step])["picks_changed_by_certification"] == 1
    # ci: the no-certification arm flies a candidate the gates rejected on every step.
    summary = analysis.analyse(evaluated)
    for mode in evaluation.MODES:
        d = summary["modes"][mode]["arms"]["no_certification"]["decisions"]
        assert d["flew_a_skill_the_gates_rejected"] == len(SEEDS)
        assert d["picks_changed_by_certification"] == len(SEEDS)


def test_rejections_split_guard_and_pds(evaluated):
    summary = analysis.analyse(evaluated)
    rejections = summary["modes"]["same_seed"]["arms"]["adaptive"]["decisions"]["rejections"]
    assert rejections["pds"] == 0  # ci: every candidate fails the task
    assert rejections["task_failure_guard"] == rejections["task_failures_total"] > 0
    step = synthetic_step([candidate("p", 0.0, (0.0, -100.0), False),
                           candidate("g", -200.0, (0.0, 0.0), False, task_failure=True)], weights=[0.5, 0.5])
    assert decisions_of("adaptive", [step])["rejections"]["task_failure_guard"] == 1
    assert decisions_of("adaptive", [step])["rejections"]["pds"] == 1


def test_budget_saturation_counts():
    steps = [synthetic_step([], [0.5, 0.5], epsilon=e, alpha=a)
             for e, a in ((0.0, 0.05), (0.5, 0.5), (0.1, 0.1))]
    bounds = decisions_of("adaptive", steps)["budget_bounds"]
    assert (bounds["epsilon_zero"], bounds["epsilon_max"], bounds["alpha_floor"], bounds["alpha_max"]) == (1, 1, 1, 1)
    assert bounds["bounds"]["alpha"] == [0.05, 0.5]  # the floor keeps 50 of 1000 samples in the tail


def test_score_gap_and_regret():
    two = synthetic_step([candidate("a", 10.0, (0.0, 0.0), True), candidate("b", 4.0, (0.0, 0.0), True),
                          candidate("c", 99.0, (0.0, 0.0), False)], weights=[0.5, 0.5])
    one = synthetic_step([candidate("a", 10.0, (0.0, 0.0), True)], weights=[0.5, 0.5])
    gap = analysis.score_gap([two, one])
    assert (gap["min"], gap["steps_with_two_or_more"], gap["steps_with_one"]) == (6.0, 1, 1)

    # The noop baseline crashes (payoff -100): "good" lands (payoff 100); "crash_high" still fails
    # the task (payoff -50) yet scores higher, so it is never the reference.
    cache = FakeCache({"good": (200.0, (100.0, -50.0)), "crash_high": (50.0, (900.0, 0.0))}, -100.0)

    def flown(delta_r: float, delta_n: Tuple[float, float]) -> Dict[str, Any]:
        return synthetic_step([], [0.5, 0.5], flown_delta_r=delta_r, flown_delta_n=list(delta_n))

    result = analysis.regret([flown(200.0, (100.0, -50.0)), flown(0.0, (0.0, 0.0)), flown(50.0, (900.0, 0.0))],
                             cache, FIXED_WEIGHTS)
    assert result["max"] == pytest.approx(225.0)  # flying noop forgoes good's 200 + 50 - 25
    assert result["min"] == pytest.approx(-275.0)  # the task-failing skill scored 500
    assert (result["steps_with_regret"], result["steps_below_zero"]) == (1, 1)


def test_prediction_error_is_zero_on_same_seed(evaluated):
    summary = analysis.analyse(evaluated)
    arms = summary["modes"]["same_seed"]["arms"]
    assert arms["no_certification"]["prediction"]["selected_steps"] == len(SEEDS)
    for arm in METAMO_ARMS:
        p = arms[arm]["prediction"]
        if p["selected_steps"]:
            assert all(v == 0.0 for v in p["mean_abs_error"].values())
            assert p["certified_landing_flown_not"] == p["certified_no_landing_flown_landed"] == 0


def test_reuse_counts_both_directions_and_per_skill(evaluated):
    summary = analysis.analyse(evaluated)
    for arm, m in summary["modes"]["held_out"]["arms"].items():
        if "reuse" not in m:
            continue
        ru, per = m["reuse"], m["reuse"]["per_skill"].values()
        assert sum(e["admitted"] for e in per) == ru["admissions"]
        assert sum(e["still_admitted"] for e in per) == ru["admissions_the_gate_also_admits_on_the_held_out_start"]
        assert sum(e["rejected"] for e in per) == ru["rejections"] > 0
        assert sum(e["admitted_there_after_rejection"] for e in per) == \
            ru["rejections_the_gate_would_admit_on_the_held_out_start"]
        assert sum(e["selected"] for e in per) == ru["selected_steps"]
    # A candidate rejected on its evaluation start that lands well on the held-out one.
    cache = FakeCache({"good": (200.0, (100.0, -50.0))}, -100.0)
    step = synthetic_step([candidate("good", -10.0, (0.0, -500.0), False)], [0.5, 0.5],
                          execution_seed=105, selected=None, result="crashed")
    ru = analysis.reuse([step], cache)
    assert (ru["rejections"], ru["rejections_the_gate_would_admit_on_the_held_out_start"]) == (1, 1)


def test_comparisons_list_differing_seeds_and_descriptive_metrics_have_no_verdict(evaluated):
    summary = analysis.analyse(evaluated)
    for data in summary["modes"].values():
        for c in data["comparisons"]:
            assert len(c["differing_seeds"]) == c["seeds_flying_different_skills"]
            assert set(c["descriptive"]) == {"flown_delta_r", "flown_safety"}
            assert all("verdict" not in d for d in c["descriptive"].values())
            assert "verdict" in c["landed"] and "verdict" in c["flown_fuel"]


def test_the_run_records_its_platform(evaluated, tmp_path):
    info = json.loads((evaluated / "run_info.json").read_text(encoding="utf-8"))
    assert info["platform"]["python"] == platform.python_version()
    assert {"os", "numpy", "torch", "gymnasium"} <= set(info["platform"])
    assert info["platform"]["torch"] != "unknown"
    # A run recorded before the platform was: still analysed, and says so.
    older = tmp_path / "older"
    shutil.copytree(evaluated, older)
    del info["platform"]
    (older / "run_info.json").write_text(json.dumps(info), encoding="utf-8")
    summary = analysis.analyse(older)
    assert summary["setup"]["platform"] is None
    assert "- platform: not recorded" in analysis.markdown(summary)


def test_the_summary_has_every_section(evaluated):
    summary = analysis.analyse(evaluated)
    assert summary["rules"] == analysis.RULES
    assert summary["setup"]["episodes"]["total"] > 0
    assert summary["setup"]["evaluation_seeds"] == {"first": 5, "last": 6, "count": 2}
    assert set(summary["mode_gap"]) == set(ARMS)
    for data in summary["modes"].values():
        for arm, m in data["arms"].items():
            assert {"outcome", "selection"} <= set(m)
            assert "regret" in m["selection"]
            if arm in METAMO_ARMS:
                assert {"decisions", "prediction", "metamo", "mdn_cvar"} <= set(m)
                assert m["mdn_cvar"] is not None  # the development settings report the MDN
                # PDS decides alone, so the reported PDS verdict always agrees with the real gates,
                # also in the no-certification arm, whose own decisions admit everything.
                assert m["mdn_cvar"]["verdict_disagreements"] == 0
    text = analysis.markdown(summary)
    for heading in ("## Setup", "### Headline", "### Outcomes", "### What changed decisions",
                    "### Selection quality", "### Certificates as predictions", "### MetaMo dynamics",
                    "### MDN and CVaR side report", "### Paired comparisons", "## Same seed against held out"):
        assert heading in text
    assert f"**Rule:** {analysis.RULES}" in text
