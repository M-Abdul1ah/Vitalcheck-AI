"""Safe, display-only contextual bandit for choosing a follow-up hint.

This module never touches the emergency gate, classifier, vision model, retrieval
or answer text. It only selects which of the standard follow-up questions is
highlighted, and updates its estimate when a user clicks "this hint helped".
"""

from __future__ import annotations

import random
from typing import Any

# The three standard follow-up questions produced by src/pipeline.py, in order.
HINT_ACTIONS = ("where", "duration", "itch_pain")
HINT_INDEX = {"where": 0, "duration": 1, "itch_pain": 2}


def new_bandit_state() -> dict[str, list[float]]:
    """Return a fresh state: action -> [clicks, rewarded_clicks]."""
    return {action: [0.0, 0.0] for action in HINT_ACTIONS}


def reward_rate(state: dict[str, list[float]], action: str) -> float:
    """Mean observed reward for an action, or 0.5 as a neutral prior."""
    clicks, rewarded = state.get(action, [0.0, 0.0])
    return float(rewarded) / float(clicks) if clicks else 0.5


def bandit_choose(state: dict[str, list[float]], epsilon: float = 0.15) -> str:
    """Epsilon-greedy choice: explore uniformly, otherwise take the best rate.

    Ties break in the fixed HINT_ACTIONS order so the display is stable.
    """
    if random.random() < max(0.0, min(1.0, epsilon)):
        return random.choice(HINT_ACTIONS)
    return max(HINT_ACTIONS, key=lambda action: reward_rate(state, action))


def bandit_reward(state: dict[str, list[float]], action: str, reward: float) -> None:
    """Record one binary reward for the chosen action."""
    if action not in state:
        state[action] = [0.0, 0.0]
    state[action][0] += 1.0
    state[action][1] += float(reward)
