import pytest

from utils.compare_four_objective_alpha import choose


def test_regional_selection_requires_priority_membership():
    outcomes = {'zero_action': {'motives': [0, 0, 0, 0]}, 'regional': {'motives': [-1, .2, 0, 0]}}
    inside = choose(outcomes, [1]*4, [.1, 1, 1, 1], [.1, .7, .1, .1], .2)
    outside = choose(outcomes, [1]*4, [.1, 1, 1, 1], [.7, .1, .1, .1], .2)
    assert inside['regional'] and inside['policy'] == 'regional'
    assert outside['fallback'] and outside['policy'] == 'zero_action'
    assert inside['admissions'] == outside['admissions'] == 1


def test_full_simplex_candidate_is_available_outside_learned_region():
    outcomes = {'zero_action': {'motives': [0, 0, 0, 0]}, 'safe': {'motives': [.1, .1, .1, .1]}}
    result = choose(outcomes, [1]*4, [.1, 1, 1, 1], [.7, .1, .1, .1], .2)
    assert result['policy'] == 'safe'
    assert not result['regional'] and not result['fallback']


def test_invalid_priorities_rejected():
    with pytest.raises(ValueError, match='priority'):
        choose({'zero_action': {'motives': [0, 0, 0, 0]}}, [1]*4, [1]*4, [1]*4, .2)
