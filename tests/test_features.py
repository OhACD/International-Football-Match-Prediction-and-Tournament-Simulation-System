"""Unit tests for Milestone 2 feature engineering modules."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

# Ensure src imports resolve when running from project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ELO_INITIAL, ELO_K, FORM_WINDOW
from src.features.build_features import build_feature_table
from src.features.elo import (
    apply_elo_update,
    expected_score,
    get_elos,
    make_elo_state,
    result_label_to_elo_score,
    update_elo,
)
from src.features.form import get_form_features, make_form_state, update_form
from src.features.rolling_stats import get_goal_features, make_goal_state, update_goals


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_toy_matches(n: int = 10) -> pd.DataFrame:
    """Return a tiny deterministic match DataFrame for testing."""
    rows = []
    # Alternate between two match-ups so both teams accumulate enough history.
    teams = [("TeamA", "TeamB"), ("TeamC", "TeamD"), ("TeamA", "TeamC")]
    for i in range(n):
        ta, tb = teams[i % len(teams)]
        # result cycles: 1, 0, -1
        result = [1, 0, -1][i % 3]
        score_a = 2 if result == 1 else 1
        score_b = 0 if result == 1 else 1 if result == 0 else 2
        rows.append(
            {
                "date": pd.Timestamp(f"2000-01-{i + 1:02d}"),
                "team_a": ta,
                "team_b": tb,
                "team_a_score": score_a,
                "team_b_score": score_b,
                "team_a_result": result,
                "neutral": False,
                "tournament": "Friendly",
            }
        )
    return pd.DataFrame(rows)


# ── Elo tests ──────────────────────────────────────────────────────────────────

def test_elo_initial_rating():
    state = make_elo_state()
    assert state["UnknownTeam"] == float(ELO_INITIAL)


def test_elo_get_elos_returns_current_state():
    state = make_elo_state()
    a, b = get_elos(state, "Brazil", "Germany")
    assert a == float(ELO_INITIAL)
    assert b == float(ELO_INITIAL)


def test_result_label_to_elo_score():
    assert result_label_to_elo_score(1) == 1.0
    assert result_label_to_elo_score(0) == 0.5
    assert result_label_to_elo_score(-1) == 0.0


def test_expected_score_equal_elos():
    # Two teams with equal Elo should have 0.5 expected score each.
    assert expected_score(1500.0, 1500.0) == pytest.approx(0.5)


def test_expected_score_stronger_team():
    # Team A is stronger — their expected score must be > 0.5.
    assert expected_score(1600.0, 1400.0) > 0.5


def test_update_elo_win_increases_winner():
    new_a, new_b = update_elo(1500.0, 1500.0, result_a=1.0, k=ELO_K)
    assert new_a > 1500.0
    assert new_b < 1500.0


def test_update_elo_draw_equal_ratings_no_change():
    # Equal teams, draw → Elo should not change (expected == actual for both).
    new_a, new_b = update_elo(1500.0, 1500.0, result_a=0.5, k=ELO_K)
    assert new_a == pytest.approx(1500.0)
    assert new_b == pytest.approx(1500.0)


def test_update_elo_sum_preserved():
    # Total Elo is conserved in a zero-sum system.
    elo_a, elo_b = 1600.0, 1400.0
    new_a, new_b = update_elo(elo_a, elo_b, result_a=1.0, k=ELO_K)
    assert new_a + new_b == pytest.approx(elo_a + elo_b)


def test_apply_elo_update_modifies_state():
    state = make_elo_state()
    apply_elo_update(state, "Brazil", "Germany", result_label=1)
    assert state["Brazil"] > float(ELO_INITIAL)
    assert state["Germany"] < float(ELO_INITIAL)


def test_apply_elo_update_does_not_touch_other_teams():
    state = make_elo_state()
    apply_elo_update(state, "Brazil", "Germany", result_label=1)
    assert state["France"] == float(ELO_INITIAL)


# ── Form tests ─────────────────────────────────────────────────────────────────

def test_form_cold_start_returns_zeros():
    state = make_form_state()
    feats = get_form_features(state, "Brazil", "team_a")
    assert feats["team_a_points_last_5"] == 0.0
    assert feats["team_a_win_rate_last_5"] == 0.0
    assert feats["team_a_unbeaten_rate_last_5"] == 0.0


def test_form_partial_history_returns_zeros():
    state = make_form_state()
    for _ in range(FORM_WINDOW - 1):
        update_form(state, "Brazil", 1)
    feats = get_form_features(state, "Brazil", "team_a")
    assert feats["team_a_points_last_5"] == 0.0


def test_form_five_wins():
    state = make_form_state()
    for _ in range(FORM_WINDOW):
        update_form(state, "Brazil", 1)
    feats = get_form_features(state, "Brazil", "team_a")
    assert feats["team_a_points_last_5"] == float(FORM_WINDOW * 3)
    assert feats["team_a_win_rate_last_5"] == pytest.approx(1.0)
    assert feats["team_a_unbeaten_rate_last_5"] == pytest.approx(1.0)


def test_form_five_losses():
    state = make_form_state()
    for _ in range(FORM_WINDOW):
        update_form(state, "Brazil", -1)
    feats = get_form_features(state, "Brazil", "team_a")
    assert feats["team_a_points_last_5"] == 0.0
    assert feats["team_a_win_rate_last_5"] == 0.0
    assert feats["team_a_unbeaten_rate_last_5"] == 0.0


def test_form_sliding_window():
    state = make_form_state()
    # 5 losses then 1 win — window should now contain 4 losses + 1 win.
    for _ in range(FORM_WINDOW):
        update_form(state, "Brazil", -1)
    update_form(state, "Brazil", 1)
    feats = get_form_features(state, "Brazil", "team_a")
    assert feats["team_a_win_rate_last_5"] == pytest.approx(1 / FORM_WINDOW)


def test_form_no_cross_team_contamination():
    state = make_form_state()
    for _ in range(FORM_WINDOW):
        update_form(state, "Brazil", 1)
    feats = get_form_features(state, "Germany", "team_b")
    assert feats["team_b_points_last_5"] == 0.0


# ── Rolling goal tests ─────────────────────────────────────────────────────────

def test_goals_cold_start_returns_zeros():
    state = make_goal_state()
    feats = get_goal_features(state, "Brazil", "team_a")
    assert feats["team_a_goals_scored_avg_last_5"] == 0.0
    assert feats["team_a_goals_conceded_avg_last_5"] == 0.0
    assert feats["team_a_goal_difference_avg_last_5"] == 0.0


def test_goals_five_matches_two_one():
    state = make_goal_state()
    for _ in range(FORM_WINDOW):
        update_goals(state, "Brazil", scored=2, conceded=1)
    feats = get_goal_features(state, "Brazil", "team_a")
    assert feats["team_a_goals_scored_avg_last_5"] == pytest.approx(2.0)
    assert feats["team_a_goals_conceded_avg_last_5"] == pytest.approx(1.0)
    assert feats["team_a_goal_difference_avg_last_5"] == pytest.approx(1.0)


def test_goals_partial_history_returns_zeros():
    state = make_goal_state()
    for _ in range(FORM_WINDOW - 1):
        update_goals(state, "Brazil", 3, 0)
    feats = get_goal_features(state, "Brazil", "team_a")
    assert feats["team_a_goals_scored_avg_last_5"] == 0.0


# ── Integration / no-leakage tests ────────────────────────────────────────────

def test_build_feature_table_row_count():
    matches = _make_toy_matches(10)
    features = build_feature_table(matches)
    assert len(features) == len(matches)


def test_build_feature_table_schema():
    matches = _make_toy_matches(10)
    features = build_feature_table(matches)
    expected_cols = [
        "date", "team_a", "team_b",
        "team_a_elo", "team_b_elo", "elo_difference",
        "team_a_points_last_5", "team_a_win_rate_last_5", "team_a_unbeaten_rate_last_5",
        "team_b_points_last_5", "team_b_win_rate_last_5", "team_b_unbeaten_rate_last_5",
        "team_a_goals_scored_avg_last_5", "team_a_goals_conceded_avg_last_5",
        "team_a_goal_difference_avg_last_5",
        "team_b_goals_scored_avg_last_5", "team_b_goals_conceded_avg_last_5",
        "team_b_goal_difference_avg_last_5",
        "neutral", "is_world_cup", "is_friendly", "is_qualifier", "is_continental",
        "team_a_result",
    ]
    for col in expected_cols:
        assert col in features.columns, f"Missing column: {col}"


def test_build_feature_table_first_match_cold_elo():
    """First match for any team pair must use ELO_INITIAL for both teams."""
    matches = _make_toy_matches(10)
    features = build_feature_table(matches)
    # TeamA vs TeamB is the very first match (row 0).
    first = features.iloc[0]
    assert first["team_a_elo"] == pytest.approx(float(ELO_INITIAL))
    assert first["team_b_elo"] == pytest.approx(float(ELO_INITIAL))


def test_build_feature_table_first_match_zero_form():
    """First match for any team must have zero rolling form features."""
    matches = _make_toy_matches(10)
    features = build_feature_table(matches)
    first = features.iloc[0]
    assert first["team_a_points_last_5"] == 0.0
    assert first["team_b_points_last_5"] == 0.0


def test_build_feature_table_no_future_leakage():
    """Verify Elo in each row equals independently computed pre-match Elo."""
    matches = _make_toy_matches(10)
    features = build_feature_table(matches)

    # Recompute Elo independently, one step at a time.
    ref_state = make_elo_state()
    for i, row in matches.iterrows():
        feat_row = features.iloc[i]
        ta, tb = row["team_a"], row["team_b"]
        # Feature row must reflect the state *before* this match.
        assert feat_row["team_a_elo"] == pytest.approx(ref_state[ta]), (
            f"Row {i}: team_a Elo mismatch"
        )
        assert feat_row["team_b_elo"] == pytest.approx(ref_state[tb]), (
            f"Row {i}: team_b Elo mismatch"
        )
        # Now update reference state.
        apply_elo_update(ref_state, ta, tb, int(row["team_a_result"]))


def test_build_feature_table_label_domain():
    """All team_a_result values must be in {-1, 0, 1}."""
    matches = _make_toy_matches(15)
    features = build_feature_table(matches)
    assert set(features["team_a_result"].unique()).issubset({-1, 0, 1})


def test_build_feature_table_elo_difference_consistent():
    matches = _make_toy_matches(10)
    features = build_feature_table(matches)
    computed = features["team_a_elo"] - features["team_b_elo"]
    pd.testing.assert_series_equal(
        features["elo_difference"].reset_index(drop=True),
        computed.reset_index(drop=True),
        check_names=False,
    )
