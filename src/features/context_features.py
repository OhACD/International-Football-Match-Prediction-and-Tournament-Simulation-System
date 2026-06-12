"""Context feature state for Milestone 5 enriched features.

Provides three stateful trackers that feed into the leakage-safe row-by-row
feature loop in build_features.py:

  - RestDays   : days since each team's last match
  - H2H        : head-to-head win rate over the last H2H_WINDOW encounters
  - Importance : match importance score derived from tournament name (stateless)
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Optional

import pandas as pd

from src.config import CONTINENTAL_KEYWORDS, FRIENDLY_KEYWORDS, QUALIFIER_KEYWORDS, WORLD_CUP_KEYWORDS

# ── Constants ─────────────────────────────────────────────────────────────────

H2H_WINDOW: int = 10
MAX_REST_DAYS: int = 365  # cap to prevent stale signals from dominating

# ── Rest-days tracking ────────────────────────────────────────────────────────

RestDaysState = dict[str, Optional[pd.Timestamp]]


def make_rest_days_state() -> RestDaysState:
    """Return a fresh rest-days state (all teams: never played)."""
    return defaultdict(lambda: None)


def get_rest_days(state: RestDaysState, team: str, current_date: pd.Timestamp) -> float:
    """Days since *team*'s last match; 0.0 on cold start, capped at MAX_REST_DAYS."""
    last = state[team]
    if last is None:
        return 0.0
    return float(min((current_date - last).days, MAX_REST_DAYS))


def update_rest_days(state: RestDaysState, team: str, match_date: pd.Timestamp) -> None:
    """Record that *team* just played on *match_date*."""
    state[team] = match_date


# ── Head-to-head record tracking ──────────────────────────────────────────────

# Key: canonically sorted (team_a, team_b) tuple.
# Values: deque of ints storing results from canonical[0]'s perspective.
H2HState = dict[tuple[str, str], deque]


def make_h2h_state() -> H2HState:
    """Return a fresh H2H state."""
    return defaultdict(lambda: deque(maxlen=H2H_WINDOW))


def _canonical(team_a: str, team_b: str) -> tuple[str, str]:
    a, b = sorted([team_a, team_b])
    return a, b


def get_h2h_win_rate(state: H2HState, team_a: str, team_b: str) -> float:
    """Return *team_a*'s win rate in the last H2H_WINDOW head-to-head meetings.

    Returns 0.0 when there is no shared history.
    """
    key = _canonical(team_a, team_b)
    history = state[key]
    if not history:
        return 0.0
    first, _ = key
    if team_a == first:
        wins = sum(1 for r in history if r == 1)
    else:
        wins = sum(1 for r in history if r == -1)
    return wins / len(history)


def update_h2h(state: H2HState, team_a: str, team_b: str, result_label: int) -> None:
    """Append the match outcome to the H2H history (stored from canonical[0]'s view)."""
    key = _canonical(team_a, team_b)
    first, _ = key
    # Store from the perspective of the alphabetically-first team.
    if team_a == first:
        state[key].append(result_label)
    else:
        state[key].append(-result_label if result_label != 0 else 0)


# ── Match-importance score (stateless) ────────────────────────────────────────

def match_importance_score(tournament: str) -> int:
    """Return an integer importance weight for a tournament name.

    Scale: 1 = friendly, 2 = other competitive / qualifier, 3 = continental, 4 = World Cup.
    """
    t = str(tournament)
    if any(k in t for k in WORLD_CUP_KEYWORDS):
        return 4
    if any(k in t for k in CONTINENTAL_KEYWORDS):
        return 3
    if any(k.lower() in t.lower() for k in QUALIFIER_KEYWORDS):
        return 2
    if any(k in t for k in FRIENDLY_KEYWORDS):
        return 1
    return 2
