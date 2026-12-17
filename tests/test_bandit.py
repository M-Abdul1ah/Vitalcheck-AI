"""Tests for the safe, display-only follow-up bandit."""

from src.bandit import (
    HINT_ACTIONS,
    bandit_choose,
    bandit_reward,
    new_bandit_state,
    reward_rate,
)


def test_new_state_has_every_action():
    state = new_bandit_state()
    assert set(state) == set(HINT_ACTIONS)
    assert all(state[a] == [0, 0] for a in HINT_ACTIONS)


def test_choose_prefers_best_action_after_rewards():
    state = new_bandit_state()
    best = HINT_ACTIONS[2]
    bandit_reward(state, best, 1.0)
    for _ in range(20):
        assert bandit_choose(state, epsilon=0.0) == best


def test_reward_updates_count_and_mean():
    state = new_bandit_state()
    action = HINT_ACTIONS[0]
    bandit_reward(state, action, 1.0)
    bandit_reward(state, action, 0.0)
    assert state[action][0] == 2
    assert abs(reward_rate(state, action) - 0.5) < 1e-9


def test_choose_explores_with_high_epsilon():
    state = new_bandit_state()
    bandit_reward(state, HINT_ACTIONS[0], 1.0)
    seen = {bandit_choose(state, epsilon=1.0) for _ in range(50)}
    assert len(seen) == len(HINT_ACTIONS)
