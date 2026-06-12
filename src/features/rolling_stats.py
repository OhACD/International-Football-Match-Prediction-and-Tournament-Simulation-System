"""Rolling goals/stats state and feature extraction functions."""

from __future__ import annotations

from collections import defaultdict, deque

from src.config import FORM_WINDOW

# GoalState maps team_name -> deque of (goals_scored, goals_conceded) tuples.
GoalState = dict[str, deque[tuple[int, int]]]


def make_goal_state() -> GoalState:
    """Return a new goal state (all teams start with empty history)."""
    return defaultdict(lambda: deque(maxlen=FORM_WINDOW))


def get_goal_features(state: GoalState, team: str, prefix: str) -> dict[str, float]:
    """Return pre-match rolling goal features for *team*.

    Cold-start: if fewer than FORM_WINDOW matches have been played, all
    features are 0.0.

    Args:
        state: Current goal state.
        team: Team name.
        prefix: Column prefix, e.g. 'team_a' or 'team_b'.

    Returns:
        Dict with keys:
          - {prefix}_goals_scored_avg_last_5
          - {prefix}_goals_conceded_avg_last_5
          - {prefix}_goal_difference_avg_last_5
    """
    history = state[team]
    if len(history) < FORM_WINDOW:
        return {
            f"{prefix}_goals_scored_avg_last_5": 0.0,
            f"{prefix}_goals_conceded_avg_last_5": 0.0,
            f"{prefix}_goal_difference_avg_last_5": 0.0,
        }

    n = FORM_WINDOW
    scored_avg = sum(s for s, _ in history) / n
    conceded_avg = sum(c for _, c in history) / n
    return {
        f"{prefix}_goals_scored_avg_last_5": scored_avg,
        f"{prefix}_goals_conceded_avg_last_5": conceded_avg,
        f"{prefix}_goal_difference_avg_last_5": scored_avg - conceded_avg,
    }


def update_goals(state: GoalState, team: str, scored: int, conceded: int) -> None:
    """Append *(scored, conceded)* to *team*'s goal history."""
    state[team].append((scored, conceded))


# ── Long-window goal stats (Milestone 5) ──────────────────────────────────────

from src.config import FORM_WINDOW_LONG  # noqa: E402

GoalStateLong = dict[str, deque]


def make_goal_state_long() -> GoalStateLong:
    """Return a new long-window goal state."""
    return defaultdict(lambda: deque(maxlen=FORM_WINDOW_LONG))


def get_goal_features_long(state: GoalStateLong, team: str, prefix: str) -> dict[str, float]:
    """Return long-window rolling goal features.

    Cold-start: all features 0.0 until FORM_WINDOW_LONG matches have been played.

    Returns keys:
      - {prefix}_goals_scored_avg_last_10
      - {prefix}_goals_conceded_avg_last_10
    """
    history = state[team]
    if len(history) < FORM_WINDOW_LONG:
        return {
            f"{prefix}_goals_scored_avg_last_10": 0.0,
            f"{prefix}_goals_conceded_avg_last_10": 0.0,
        }
    n = FORM_WINDOW_LONG
    scored_avg = sum(s for s, _ in history) / n
    conceded_avg = sum(c for _, c in history) / n
    return {
        f"{prefix}_goals_scored_avg_last_10": scored_avg,
        f"{prefix}_goals_conceded_avg_last_10": conceded_avg,
    }


def update_goals_long(state: GoalStateLong, team: str, scored: int, conceded: int) -> None:
    """Append *(scored, conceded)* to *team*'s long-window goal history."""
    state[team].append((scored, conceded))

