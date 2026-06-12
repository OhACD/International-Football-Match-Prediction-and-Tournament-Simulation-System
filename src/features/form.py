"""Rolling form state and feature extraction functions."""

from __future__ import annotations

from collections import defaultdict, deque

from src.config import FORM_WINDOW

# FormState maps team_name -> deque of recent result labels (oldest first).
# Labels: -1 (loss), 0 (draw), 1 (win) from team A's perspective within the
# context of each individual match (i.e. from that team's own perspective).
FormState = dict[str, deque[int]]


def make_form_state() -> FormState:
    """Return a new form state (all teams start with empty history)."""
    return defaultdict(lambda: deque(maxlen=FORM_WINDOW))


def get_form_features(state: FormState, team: str, prefix: str) -> dict[str, float]:
    """Return pre-match rolling form features for *team*.

    Cold-start: if fewer than FORM_WINDOW matches have been played, all
    features are 0.0 (not partial averages).

    Args:
        state: Current form state.
        team: Team name.
        prefix: Column prefix, e.g. 'team_a' or 'team_b'.

    Returns:
        Dict with keys:
          - {prefix}_points_last_5
          - {prefix}_win_rate_last_5
          - {prefix}_unbeaten_rate_last_5
    """
    history = state[team]
    if len(history) < FORM_WINDOW:
        return {
            f"{prefix}_points_last_5": 0.0,
            f"{prefix}_win_rate_last_5": 0.0,
            f"{prefix}_unbeaten_rate_last_5": 0.0,
        }

    points = sum(3 if r == 1 else 1 if r == 0 else 0 for r in history)
    wins = sum(1 for r in history if r == 1)
    unbeaten = sum(1 for r in history if r >= 0)
    n = FORM_WINDOW
    return {
        f"{prefix}_points_last_5": float(points),
        f"{prefix}_win_rate_last_5": wins / n,
        f"{prefix}_unbeaten_rate_last_5": unbeaten / n,
    }


def update_form(state: FormState, team: str, result_label: int) -> None:
    """Append *result_label* to *team*'s form history (from team's perspective)."""
    state[team].append(result_label)


# ── Long-window form (Milestone 5) ────────────────────────────────────────────

from src.config import FORM_WINDOW_LONG  # noqa: E402

FormStateLong = dict[str, deque]


def make_form_state_long() -> FormStateLong:
    """Return a new long-window form state."""
    return defaultdict(lambda: deque(maxlen=FORM_WINDOW_LONG))


def get_form_features_long(state: FormStateLong, team: str, prefix: str) -> dict[str, float]:
    """Return long-window rolling form features.

    Cold-start: all features 0.0 until FORM_WINDOW_LONG matches have been played.

    Returns keys:
      - {prefix}_points_last_10
      - {prefix}_win_rate_last_10
    """
    history = state[team]
    if len(history) < FORM_WINDOW_LONG:
        return {
            f"{prefix}_points_last_10": 0.0,
            f"{prefix}_win_rate_last_10": 0.0,
        }
    n = FORM_WINDOW_LONG
    points = sum(3 if r == 1 else 1 if r == 0 else 0 for r in history)
    wins = sum(1 for r in history if r == 1)
    return {
        f"{prefix}_points_last_10": float(points),
        f"{prefix}_win_rate_last_10": wins / n,
    }


def update_form_long(state: FormStateLong, team: str, result_label: int) -> None:
    """Append *result_label* to *team*'s long-window form history."""
    state[team].append(result_label)

