"""Elo rating state and update functions."""

from __future__ import annotations

from collections import defaultdict

from src.config import ELO_INITIAL, ELO_K

# EloState is a plain dict: team_name -> current Elo rating.
# Use make_elo_state() to create one; teams not yet seen default to ELO_INITIAL.
EloState = dict[str, float]


def make_elo_state() -> EloState:
    """Return a new Elo state with every team initialised to ELO_INITIAL."""
    return defaultdict(lambda: float(ELO_INITIAL))


def expected_score(elo_a: float, elo_b: float) -> float:
    """Expected score for team A given both Elo ratings (0..1 scale)."""
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def result_label_to_elo_score(label: int) -> float:
    """Convert team-A result label (-1/0/1) to Elo actual score (0/0.5/1)."""
    if label == 1:
        return 1.0
    if label == 0:
        return 0.5
    return 0.0  # label == -1


def update_elo(
    elo_a: float,
    elo_b: float,
    result_a: float,
    k: float = ELO_K,
) -> tuple[float, float]:
    """Return updated (elo_a, elo_b) after one match.

    Args:
        elo_a: Pre-match Elo of team A.
        elo_b: Pre-match Elo of team B.
        result_a: Actual score for team A in Elo terms (1.0 win, 0.5 draw, 0.0 loss).
        k: K-factor.

    Returns:
        Tuple (new_elo_a, new_elo_b).
    """
    exp_a = expected_score(elo_a, elo_b)
    exp_b = 1.0 - exp_a
    result_b = 1.0 - result_a
    return (
        elo_a + k * (result_a - exp_a),
        elo_b + k * (result_b - exp_b),
    )


def get_elos(state: EloState, team_a: str, team_b: str) -> tuple[float, float]:
    """Return pre-match (elo_a, elo_b) from state without modifying it."""
    return state[team_a], state[team_b]


def apply_elo_update(state: EloState, team_a: str, team_b: str, result_label: int) -> None:
    """Update state in-place for both teams based on match result label."""
    elo_a, elo_b = state[team_a], state[team_b]
    result_a = result_label_to_elo_score(result_label)
    new_a, new_b = update_elo(elo_a, elo_b, result_a)
    state[team_a] = new_a
    state[team_b] = new_b


# ── Elo trend (Milestone 5) ───────────────────────────────────────────────────
# Tracks the pre-match Elo at each match so we can derive a momentum signal.

from collections import deque  # noqa: E402  (local import to minimise top-level deps)

_ELO_TREND_WINDOW: int = 5
EloTrendState = dict[str, deque]


def make_elo_trend_state() -> EloTrendState:
    """Return a new Elo-trend state (empty history for all teams)."""
    return defaultdict(lambda: deque(maxlen=_ELO_TREND_WINDOW))


def get_elo_trend(trend_state: EloTrendState, team: str, current_elo: float) -> float:
    """Return Elo change over the last _ELO_TREND_WINDOW matches.

    Computes (current_elo - elo_5_matches_ago).  Returns 0.0 on cold start
    (fewer than _ELO_TREND_WINDOW prior matches recorded).
    """
    history = trend_state[team]
    if len(history) < _ELO_TREND_WINDOW:
        return 0.0
    return current_elo - history[0]  # history[0] is the oldest entry


def update_elo_trend(trend_state: EloTrendState, team: str, pre_match_elo: float) -> None:
    """Append the pre-match Elo for *team* to the trend history."""
    trend_state[team].append(pre_match_elo)

