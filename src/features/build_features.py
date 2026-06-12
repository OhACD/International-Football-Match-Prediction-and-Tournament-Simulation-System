"""Build the leakage-safe feature table from the cleaned match dataset."""

from __future__ import annotations

import pandas as pd

from src.config import (
    CLEAN_PARQUET_PATH,
    CONTINENTAL_KEYWORDS,
    FEATURE_CSV_PATH,
    FEATURE_PARQUET_PATH,
    FEATURE_V2_CSV_PATH,
    FEATURE_V2_PARQUET_PATH,
    FRIENDLY_KEYWORDS,
    QUALIFIER_KEYWORDS,
    WORLD_CUP_KEYWORDS,
)
from src.features.context_features import (
    get_h2h_win_rate,
    get_rest_days,
    make_h2h_state,
    make_rest_days_state,
    match_importance_score,
    update_h2h,
    update_rest_days,
)
from src.features.elo import (
    apply_elo_update,
    get_elo_trend,
    get_elos,
    make_elo_state,
    make_elo_trend_state,
    update_elo_trend,
)
from src.features.form import (
    get_form_features,
    get_form_features_long,
    make_form_state,
    make_form_state_long,
    update_form,
    update_form_long,
)
from src.features.rolling_stats import (
    get_goal_features,
    get_goal_features_long,
    make_goal_state,
    make_goal_state_long,
    update_goals,
    update_goals_long,
)


def _tournament_flags(tournament: str) -> dict[str, int]:
    """Derive binary tournament-tier flags from the tournament name string."""
    t = str(tournament)
    return {
        "is_world_cup": int(any(k in t for k in WORLD_CUP_KEYWORDS)),
        "is_friendly": int(any(k in t for k in FRIENDLY_KEYWORDS)),
        "is_qualifier": int(any(k.lower() in t.lower() for k in QUALIFIER_KEYWORDS)),
        "is_continental": int(any(k in t for k in CONTINENTAL_KEYWORDS)),
    }


def build_feature_table(matches: pd.DataFrame | None = None, enriched: bool = False) -> pd.DataFrame:
    """Build a leakage-safe feature table row-by-row.

    The algorithm for each match:
      1. Snapshot all pre-match features (Elo, form, goals) for both teams.
      2. Append context features (neutral, tournament flags).
      3. When *enriched* is True, also snapshot v2 features (rest days, Elo
         trend, long-window form/goals, H2H, match importance, draw proxy).
      4. Store the match label and identifiers.
      5. Update all state objects from the match result (no leakage).

    Args:
        matches: Optional pre-loaded DataFrame (must have the schema produced
            by Phase 1 cleaning). Loads from CLEAN_PARQUET_PATH when None.
        enriched: When True, compute and append Milestone 5 v2 features.

    Returns:
        DataFrame with one row per match, all features leakage-safe.
    """
    if matches is None:
        matches = pd.read_parquet(CLEAN_PARQUET_PATH)

    # Guarantee chronological order.
    matches = matches.sort_values("date").reset_index(drop=True)

    elo_state = make_elo_state()
    form_state = make_form_state()
    goal_state = make_goal_state()

    # v2 states – only initialised when enriched=True
    if enriched:
        rest_state = make_rest_days_state()
        h2h_state = make_h2h_state()
        elo_trend_state = make_elo_trend_state()
        form_state_long = make_form_state_long()
        goal_state_long = make_goal_state_long()

    rows: list[dict] = []

    for _, row in matches.iterrows():
        team_a: str = row["team_a"]
        team_b: str = row["team_b"]
        result_label: int = int(row["team_a_result"])
        score_a: int = int(row["team_a_score"])
        score_b: int = int(row["team_b_score"])
        match_date = row["date"]

        # ── 1. Pre-match feature snapshot ────────────────────────────────────
        elo_a, elo_b = get_elos(elo_state, team_a, team_b)

        feature_row: dict = {
            "date": match_date,
            "team_a": team_a,
            "team_b": team_b,
            # Elo features
            "team_a_elo": elo_a,
            "team_b_elo": elo_b,
            "elo_difference": elo_a - elo_b,
        }

        feature_row.update(get_form_features(form_state, team_a, "team_a"))
        feature_row.update(get_form_features(form_state, team_b, "team_b"))
        feature_row.update(get_goal_features(goal_state, team_a, "team_a"))
        feature_row.update(get_goal_features(goal_state, team_b, "team_b"))

        # ── 2. Context features ───────────────────────────────────────────────
        feature_row["neutral"] = int(bool(row["neutral"]))
        feature_row.update(_tournament_flags(row["tournament"]))

        # ── 3. v2 enriched features (Milestone 5) ─────────────────────────────
        if enriched:
            # Rest days
            feature_row["rest_days_a"] = get_rest_days(rest_state, team_a, match_date)
            feature_row["rest_days_b"] = get_rest_days(rest_state, team_b, match_date)
            # Elo trend and draw-zone proxy
            elo_trend_a = get_elo_trend(elo_trend_state, team_a, elo_a)
            elo_trend_b = get_elo_trend(elo_trend_state, team_b, elo_b)
            feature_row["elo_trend_a"] = elo_trend_a
            feature_row["elo_trend_b"] = elo_trend_b
            feature_row["elo_abs_difference"] = abs(elo_a - elo_b)
            # Long-window form
            feature_row.update(get_form_features_long(form_state_long, team_a, "team_a"))
            feature_row.update(get_form_features_long(form_state_long, team_b, "team_b"))
            # Long-window goals
            feature_row.update(get_goal_features_long(goal_state_long, team_a, "team_a"))
            feature_row.update(get_goal_features_long(goal_state_long, team_b, "team_b"))
            # Head-to-head
            feature_row["h2h_win_rate_a"] = get_h2h_win_rate(h2h_state, team_a, team_b)
            # Match importance
            feature_row["match_importance"] = match_importance_score(row["tournament"])

        # ── 4. Label ──────────────────────────────────────────────────────────
        feature_row["team_a_result"] = result_label

        rows.append(feature_row)

        # ── 5. State updates (AFTER row creation — no leakage) ────────────────
        apply_elo_update(elo_state, team_a, team_b, result_label)
        update_form(form_state, team_a, result_label)
        update_form(form_state, team_b, -result_label if result_label != 0 else 0)
        update_goals(goal_state, team_a, score_a, score_b)
        update_goals(goal_state, team_b, score_b, score_a)

        if enriched:
            update_elo_trend(elo_trend_state, team_a, elo_a)
            update_elo_trend(elo_trend_state, team_b, elo_b)
            update_rest_days(rest_state, team_a, match_date)
            update_rest_days(rest_state, team_b, match_date)
            update_form_long(form_state_long, team_a, result_label)
            update_form_long(form_state_long, team_b, -result_label if result_label != 0 else 0)
            update_goals_long(goal_state_long, team_a, score_a, score_b)
            update_goals_long(goal_state_long, team_b, score_b, score_a)
            update_h2h(h2h_state, team_a, team_b, result_label)

    features = pd.DataFrame(rows)
    return features


def save_feature_table(features: pd.DataFrame) -> None:
    """Save the v1 feature table to both Parquet and CSV."""
    FEATURE_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURE_PARQUET_PATH, index=False)
    features.to_csv(FEATURE_CSV_PATH, index=False)


def save_v2_feature_table(features: pd.DataFrame) -> None:
    """Save the v2 (enriched) feature table to both Parquet and CSV."""
    FEATURE_V2_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURE_V2_PARQUET_PATH, index=False)
    features.to_csv(FEATURE_V2_CSV_PATH, index=False)

