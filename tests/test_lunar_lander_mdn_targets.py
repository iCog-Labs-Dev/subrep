"""The MDN's training targets, on hand-checked cases.

Two admitted skills on two objectives:
  a: certified delta_r 1, delta_n (1, 0)  -> score 1 + w_safety
  b: certified delta_r 1, delta_n (0, 1)  -> score 1 + w_fuel
SubRep picks a when w_safety >= 0.5 (the tie goes to the lower id), b otherwise.
On the unseen start a does badly (gain -1 + 0.5 w_safety < 0 for every w) and
b holds up (gain w_fuel >= 0), so W* is exactly {w_safety < 0.5}.
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.lunar_lander_mdn.targets import (
    Option,
    decision_targets,
    outcome_weight_set,
    picks,
    simplex_lattice,
    support_target,
)

A = Option("a", 1.0, (1.0, 0.0), held_out_delta_r=-1.0, held_out_delta_n=(0.5, 0.0))
B = Option("b", 1.0, (0.0, 1.0), held_out_delta_r=0.0, held_out_delta_n=(0.0, 1.0))
W_META = (0.7, 0.3)


def test_the_lattice():
    two = simplex_lattice(2)
    assert two.shape == (1001, 2)
    assert np.allclose(two.sum(axis=1), 1.0)
    assert simplex_lattice(3).shape == (1326, 3)
    assert simplex_lattice(2, step=0.5).tolist() == [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]


def test_the_pick_breaks_ties_to_the_lowest_id():
    lattice = np.array([[0.5, 0.5], [0.6, 0.4], [0.4, 0.6]])
    chosen = picks([B, A], lattice)  # given out of id order on purpose
    assert [[B, A][i].skill_id for i in chosen] == ["a", "a", "b"]


def test_the_outcome_weight_set_on_two_objectives():
    weight_set = outcome_weight_set([A, B], simplex_lattice(2))
    assert len(weight_set) == 500
    assert weight_set[:, 0].max() == pytest.approx(0.499)
    assert weight_set[:, 0].mean() == pytest.approx(0.2495)

    targets = decision_targets(W_META, [A, B], lam=0.5, kappa=50.0)
    assert targets["weight_set_size"] == 500
    assert targets["w_target"] == pytest.approx([0.47475, 0.52525])
    assert targets["alpha"] == pytest.approx([50 * 0.47475, 50 * 0.52525])
    assert targets["support"] == pytest.approx([0.7, 1.0])

    assert decision_targets(W_META, [A, B], lam=0.0, kappa=20.0)["w_target"] == pytest.approx(W_META)


def test_support_targets_are_feasible_and_hold_metamos_weight():
    rng = np.random.default_rng(0)
    lattice = simplex_lattice(2)
    for _ in range(200):
        options = [
            Option(f"s{i}", *rng.normal(size=1), tuple(rng.normal(size=2)),
                   held_out_delta_r=float(rng.normal()), held_out_delta_n=tuple(rng.normal(size=2)))
            for i in range(3)
        ]
        w_meta = rng.dirichlet((2.0, 2.0))
        support = support_target(w_meta, outcome_weight_set(options, lattice))
        if support is None:
            continue
        assert support.sum() >= 1.0 - 1e-9
        assert np.all(support >= w_meta) and np.all(support <= 1.0)


def test_no_admission_and_empty_sets_carry_no_outcome_target():
    for options in ([], [Option("noop", 0.0, (0.0, 0.0), 0.0, (0.0, 0.0))]):
        targets = decision_targets(W_META, options, lam=0.5, kappa=50.0)
        assert targets["support"] is None and targets["weight_set_size"] is None
        assert targets["w_target"] == pytest.approx(W_META)

    failing = Option("f", 1.0, (1.0, 1.0), held_out_delta_r=-5.0, held_out_delta_n=(0.0, 0.0))
    targets = decision_targets(W_META, [failing], lam=0.5, kappa=50.0)
    assert targets["weight_set_size"] == 0
    assert targets["support"] is None
    assert targets["w_target"] == pytest.approx(W_META), "an empty W* leaves MetaMo's weight"


def test_three_objectives():
    good = Option("g", 1.0, (1.0, 1.0, 1.0), held_out_delta_r=1.0, held_out_delta_n=(0.0, 0.0, 0.0))
    targets = decision_targets((0.2, 0.3, 0.5), [good], lam=1.0, kappa=30.0)
    assert targets["weight_set_size"] == 1326
    assert targets["w_target"] == pytest.approx([1 / 3, 1 / 3, 1 / 3], abs=1e-9)
    assert targets["support"] == pytest.approx([1.0, 1.0, 1.0])


def test_inputs_are_checked():
    with pytest.raises(ValueError, match="simplex"):
        decision_targets((0.7, 0.7), [A], lam=0.5, kappa=50.0)
    with pytest.raises(ValueError, match="kappa"):
        decision_targets(W_META, [A], lam=0.5, kappa=0.0)
    with pytest.raises(ValueError, match="lambda"):
        decision_targets(W_META, [A, B], lam=1.5, kappa=50.0)
    with pytest.raises(ValueError, match="another number of objectives"):
        decision_targets((0.2, 0.3, 0.5), [A], lam=0.5, kappa=50.0)
