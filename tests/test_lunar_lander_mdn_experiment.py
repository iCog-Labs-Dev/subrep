"""The MDN experiment: collection, the selection rule, the comparison runner and its summary.

A tiny setup keeps this fast: the `ci` candidates (no PPO checkpoint), sequences
of two starts, and an untrained MDN with the right input features. Every `ci`
candidate crashes like the noop baseline, so these tests check the plumbing,
not results.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bridge._loader import is_available

pytestmark = pytest.mark.skipif(
    not is_available(), reason="MetaMo checkout not found (see bridge/_loader.py for search paths)"
)

REPO = Path(__file__).resolve().parents[1]
DEVELOPMENT = REPO / "experiments" / "lunar_lander_mdn" / "development_settings.json"
CHECKPOINT = REPO / "models" / "lunar_metamo_mdn.pth"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Settings, an untrained checkpoint and the caches for a two-start-sequence setup."""
    import torch

    from bridge.mdn_priorities import ContextualMdnPriorities
    from experiments.lunar_lander_mdn import loop
    from generator.mdn import MotiveDecompositionNetwork

    folder = tmp_path_factory.mktemp("mdn_experiment")
    settings = json.loads(DEVELOPMENT.read_text(encoding="utf-8"))
    settings.update(
        candidates="ci",
        sequence_length=2,
        seeds={"training": [700000, 700003], "validation": [730000, 730003], "final": [760000, 760001]},
        regimes={"natural": {}, "varied_goals": {"goal_jitter": 0.2},
                 "sustained_caution": {"forced_noop_steps": 2}, "recovery": {"forced_noop_steps": 1}},
        data_dir=str(folder / "data"),
        checkpoint=str(folder / "mdn.pth"),
        arms=["direct", "mdn", "mdn_full_simplex", "mdn_selection", "fixed"],
    )
    path = folder / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    settings = loop.load_settings(path)

    names = loop.feature_names(settings)
    torch.manual_seed(0)
    network = MotiveDecompositionNetwork(input_dim=len(names), num_objectives=2, hidden_dim=8, num_skills=1)
    model = ContextualMdnPriorities(network, objectives=("Safety", "Fuel"), feature_names=names,
                                    mean=np.zeros(len(names)), scale=np.ones(len(names)))
    model.save(settings["checkpoint"])
    caches = {split: loop.cache_for(settings, split, workers=1)[0] for split in ("training", "validation")}
    return {"settings": settings, "path": path, "folder": folder, "model": model, "caches": caches}


def test_forced_steps_are_flagged(tiny):
    from experiments.lunar_lander_mdn import loop

    rows = loop.collect_split(tiny["settings"], "training", tiny["caches"]["training"])
    assert len(rows) == 4 * 4  # four regimes over two sequences of two starts
    for row in rows:
        forced_steps = {"sustained_caution": 2, "recovery": 1}.get(row["regime"], 0)
        assert row["forced"] == (row["step"] < forced_steps)
        if row["forced"]:
            assert row["flown_skill_id"] == "noop"
            assert row["feedback"]["admitted"] is False
        assert "selected" in row and "flown_skill_id" in row
        assert len(row["psi"]) == 28
    varied = [r for r in rows if r["regime"] == "varied_goals"]
    assert varied[0]["initial_goals"] != varied[-1]["initial_goals"], "one goal draw per sequence"


def test_training_data_never_uses_the_final_starts(tiny):
    from experiments.lunar_lander_mdn import loop

    with pytest.raises(loop.SettingsError, match="development starts only"):
        loop.collect_split(tiny["settings"], "final", tiny["caches"]["validation"])


def test_the_comparison_forces_no_flight(tiny):
    from experiments.lunar_lander_mdn.run_comparison import run_arm

    for arm in ("direct", "mdn", "fixed"):
        steps = run_arm(arm, {**tiny["settings"], "comparison_split": "validation"},
                        tiny["caches"]["validation"], tiny["model"], 10000)
        assert len(steps) == 4
        for step in steps:
            assert step["forced"] is False
            assert step["flown_skill_id"] == (step["selected"] or "noop")
            assert step["flight_seed"] == step["seed"] + 10000


def test_sequences_are_independent(tiny):
    """The second sequence run alone, with a fresh controller, equals it run after the first."""
    from experiments.lunar_lander_mdn import loop
    from experiments.lunar_lander_mdn.run_comparison import run_arm

    settings = {**tiny["settings"], "comparison_split": "validation"}
    together = [s for s in run_arm("mdn", settings, tiny["caches"]["validation"], tiny["model"], 10000)
                if s["sequence"] == 1]
    second_seeds = loop.sequences(settings, "validation")[1]
    alone = loop.run_sequence(loop.arm_controller("mdn", settings, tiny["model"]), tiny["caches"]["validation"],
                              second_seeds, settings=settings, flight_offset=10000)
    for a, b in zip(together, alone):
        a = {k: v for k, v in a.items() if k != "sequence"}
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert together[0]["feedback"] is not None
    assert together[0]["psi"][-1] == 0.0, "a sequence starts with no feedback carried over"


def test_direct_matches_the_adaptive_arm(tiny):
    """On the same starts, the direct arm decides and flies as the finished evaluation's adaptive arm."""
    from experiments.lunar_lander_adaptive.run_evaluation import run_metamo_arm
    from experiments.lunar_lander_mdn import loop

    settings = tiny["settings"]
    seeds = loop.split_seeds(settings, "validation")
    adaptive_settings = json.loads((REPO / "experiments" / "lunar_lander_adaptive" /
                                    "development_settings.json").read_text(encoding="utf-8"))
    adaptive_settings.update(candidates="ci", evaluation_seeds=[seeds[0], seeds[-1]],
                             held_out_execution_offset=10000, mdn=None)
    adaptive = run_metamo_arm("adaptive", adaptive_settings, tiny["caches"]["validation"], 10000)["steps"]
    direct = loop.run_sequence(loop.arm_controller("direct", settings), tiny["caches"]["validation"], seeds,
                               settings=settings, flight_offset=10000)
    keys = ("seed", "signal", "selected", "flown_skill_id", "result", "flown_delta_r", "flown_delta_n",
            "pds_tolerance", "feedback")
    for a, d in zip(adaptive, direct):
        assert {k: a[k] for k in keys} == {k: d[k] for k in keys}
        assert [c["admitted"] for c in a["candidates"]] == [c["admitted"] for c in d["candidates"]]


def test_reserved_seeds_need_frozen_settings(tiny):
    from experiments.lunar_lander_mdn import loop
    from experiments.lunar_lander_mdn.run_comparison import run

    final = dict(json.loads(tiny["path"].read_text(encoding="utf-8")), comparison_split="final")
    path = tiny["folder"] / "final_settings.json"
    path.write_text(json.dumps(final), encoding="utf-8")
    with pytest.raises(loop.SettingsError, match="not committed"):
        run(path)
    with pytest.raises(loop.SettingsError, match="final starts need frozen"):
        run(path, allow_unfrozen=True, out=tiny["folder"] / "refused")


def test_a_checkpoint_that_differs_from_the_frozen_one_is_refused(tiny):
    from experiments.lunar_lander_mdn import loop
    from experiments.lunar_lander_mdn.run_comparison import load_checkpoint

    with pytest.raises(loop.SettingsError, match="sha256"):
        load_checkpoint({**tiny["settings"], "checkpoint_sha256": "0" * 64})


def test_splits_are_by_start(tiny):
    from experiments.lunar_lander_mdn import loop

    settings = loop.load_settings(DEVELOPMENT)
    starts = {split: set(loop.split_seeds(settings, split)) for split in loop.SPLITS}
    offset = settings["held_out_execution_offset"]
    for a in loop.SPLITS:
        for b in loop.SPLITS:
            if a != b:
                assert not starts[a] & starts[b]
                assert not {s + offset for s in starts[a]} & starts[b]
    assert [len(starts[s]) for s in loop.SPLITS] == [400, 100, 300]

    overlapping = dict(json.loads(DEVELOPMENT.read_text(encoding="utf-8")))
    overlapping["seeds"] = {"training": [1, 20], "validation": [11, 30], "final": [100, 109]}
    path = tiny["folder"] / "overlap.json"
    path.write_text(json.dumps(overlapping), encoding="utf-8")
    with pytest.raises(loop.SettingsError, match="overlap"):
        loop.load_settings(path)


def test_the_selection_rule_picks_lambda_and_kappa():
    from experiments.lunar_lander_mdn.train import choose

    coverage = {"metamo_inside_region_min": 0.9, "refusal_rate_max": 0.1}

    def row(lam, kappa, landed, fuel, inside=0.95, refused=0.05):
        return {"lambda": lam, "kappa": kappa, "validation_arm": {
            "landed_rate": landed, "mean_flown_fuel": fuel,
            "metamo_inside_region_rate": inside, "refusal_rate": refused}}

    table = [
        row(0.0, 20.0, 0.90, -100.0, inside=0.5),  # best landing, but fails coverage
        row(0.25, 50.0, 0.80, -90.0),
        row(0.25, 100.0, 0.80, -90.0),            # ties the one above: the smaller kappa wins
        row(0.5, 20.0, 0.80, -120.0),             # same landing, more fuel used
        row(0.5, 50.0, 0.70, -10.0, refused=0.2),  # fails coverage
    ]
    assert (choose(table, coverage)["lambda"], choose(table, coverage)["kappa"]) == (0.25, 50.0)
    assert choose([table[0], table[4]], coverage) is None


def test_the_summary_has_every_section(tiny):
    from experiments.lunar_lander_mdn.analyse import analyse, markdown
    from experiments.lunar_lander_mdn.run_comparison import run

    out = tiny["folder"] / "comparison"
    run(tiny["path"], allow_unfrozen=True, out=out, workers=1)
    summary = analyse(out)
    for mode in ("held_out", "same_seed"):
        entry = summary["modes"][mode]
        assert set(entry["arms"]) == {"direct", "mdn", "mdn_full_simplex", "mdn_selection", "fixed"}
        assert entry["primary_comparison"]["arms"] == ["mdn", "direct"]
        assert entry["secondary_comparison"]["arms"] == ["mdn", "mdn_full_simplex"]
        for name in ("landed_rate", "mean_flown_fuel"):
            assert "verdict" in entry["primary_comparison"][name]
        assert "verdict" not in entry["primary_comparison"]["landed_only_fuel"], "descriptive only"
        mdn = entry["arms"]["mdn"]
        for key in ("admissions", "guard_rejections", "cvar_only_admissions_on_the_unseen_start",
                    "selection_changes_vs_direct", "abstentions", "refusals", "metamo_inside_mdn_region_rate"):
            assert key in mdn
    text = markdown(summary)
    for heading in ("# MetaMo-conditioned MDN: comparison summary", "## held_out", "## same_seed",
                    "primary comparison: mdn vs direct", "secondary comparison: mdn vs mdn_full_simplex"):
        assert heading in text
    assert (out / "summary.json").is_file()


def test_fuel_is_also_compared_where_both_arms_landed():
    """A crash spends less fuel; only the starts where both landed are compared here."""
    from experiments.lunar_lander_mdn.analyse import landed_only_fuel

    def step(result, fuel):
        return {"result": result, "flown_delta_n": [0.0, fuel]}

    a = [[step("landed", -100.0), step("crashed", -10.0)], [step("crashed", -5.0)]]
    b = [[step("landed", -110.0), step("landed", -120.0)], [step("landed", -90.0)]]
    out = landed_only_fuel(a, b)
    assert out["steps_where_both_landed"] == 1
    assert out["sequences_with_such_steps"] == 1, "the second sequence has no start where both landed"
    assert out["pooled_mean_difference"] == pytest.approx(10.0)
    assert out["mean_difference"] == pytest.approx(10.0)
    assert landed_only_fuel([[step("crashed", 0.0)]], [[step("landed", -1.0)]])["pooled_mean_difference"] is None


def test_the_frozen_settings_fix_the_committed_checkpoint():
    import hashlib

    from experiments.lunar_lander_mdn import loop

    frozen = loop.load_settings(REPO / "experiments" / "lunar_lander_mdn" / "frozen_settings.json")
    development = loop.load_settings(DEVELOPMENT)
    assert frozen["comparison_split"] == "final"
    assert frozen["checkpoint_sha256"] == hashlib.sha256((REPO / frozen["checkpoint"]).read_bytes()).hexdigest()
    differing = {k for k in set(frozen) | set(development) if frozen.get(k) != development.get(k)}
    assert differing == {"purpose", "comparison_split", "checkpoint_sha256"}


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="the trained checkpoint is not in models/")
def test_the_trained_checkpoint_responds_to_motivation():
    """Direction only: more Securing, or a higher Self goal, gives a higher mean Safety weight."""
    from bridge.mdn_priorities import ContextualMdnPriorities
    from experiments.lunar_lander_mdn import examples, loop

    settings = loop.load_settings(DEVELOPMENT)
    model = ContextualMdnPriorities.load(CHECKPOINT, ("Safety", "Fuel"), feature_names=loop.feature_names(settings))
    tables = examples.sweeps(model, settings, examples.start_observation())
    for name in ("securing", "self_goal"):
        rows = tables[name]
        assert rows[-1]["metamo_safety_weight"] > rows[0]["metamo_safety_weight"]
        assert rows[-1]["mdn_safety_weight"] > rows[0]["mdn_safety_weight"], name
