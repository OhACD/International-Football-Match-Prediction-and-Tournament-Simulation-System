"""Tests for Milestone 5 enriched features, GBM models, and pipeline contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import build_feature_table
from src.features.context_features import (
    get_h2h_win_rate,
    get_rest_days,
    make_h2h_state,
    make_rest_days_state,
    match_importance_score,
    update_h2h,
    update_rest_days,
)
from src.features.elo import get_elo_trend, make_elo_trend_state, update_elo_trend
from src.features.form import get_form_features_long, make_form_state_long, update_form_long
from src.features.rolling_stats import (
    get_goal_features_long,
    make_goal_state_long,
    update_goals_long,
)
from src.evaluation.backtesting import run_rolling_window_backtest
from src.evaluation.calibration import (
    apply_draw_threshold,
    calibration_sweep,
    draw_threshold_sweep,
)


# ── Shared fixture ─────────────────────────────────────────────────────────────

def _make_toy_matches(n: int = 12) -> pd.DataFrame:
    """Return a deterministic cleaned-match DataFrame suitable for feature tests."""
    rows = []
    pairs = [("TeamA", "TeamB"), ("TeamC", "TeamD"), ("TeamA", "TeamC")]
    for i in range(n):
        ta, tb = pairs[i % len(pairs)]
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


# ── Rest days ─────────────────────────────────────────────────────────────────

def test_rest_days_cold_start_returns_zero() -> None:
    state = make_rest_days_state()
    assert get_rest_days(state, "Brazil", pd.Timestamp("2020-01-10")) == 0.0


def test_rest_days_returns_elapsed_days() -> None:
    state = make_rest_days_state()
    update_rest_days(state, "Brazil", pd.Timestamp("2020-01-01"))
    result = get_rest_days(state, "Brazil", pd.Timestamp("2020-01-15"))
    assert result == 14.0


def test_rest_days_capped_at_max() -> None:
    state = make_rest_days_state()
    update_rest_days(state, "Brazil", pd.Timestamp("2000-01-01"))
    assert get_rest_days(state, "Brazil", pd.Timestamp("2010-01-01")) == 365.0


# ── H2H ───────────────────────────────────────────────────────────────────────

def test_h2h_cold_start_returns_zero() -> None:
    state = make_h2h_state()
    assert get_h2h_win_rate(state, "Germany", "France") == 0.0


def test_h2h_win_rate_reflects_history() -> None:
    state = make_h2h_state()
    update_h2h(state, "Germany", "France", 1)   # Germany wins
    update_h2h(state, "Germany", "France", 1)   # Germany wins
    update_h2h(state, "Germany", "France", -1)  # Germany loses
    rate = get_h2h_win_rate(state, "Germany", "France")
    assert abs(rate - 2 / 3) < 1e-9


def test_h2h_perspective_flips_for_opponent() -> None:
    state = make_h2h_state()
    update_h2h(state, "Germany", "France", 1)  # Germany wins
    rate_germany = get_h2h_win_rate(state, "Germany", "France")
    rate_france = get_h2h_win_rate(state, "France", "Germany")
    assert rate_germany == 1.0
    assert rate_france == 0.0


# ── Match importance ──────────────────────────────────────────────────────────

def test_match_importance_world_cup() -> None:
    assert match_importance_score("FIFA World Cup") == 4


def test_match_importance_friendly() -> None:
    assert match_importance_score("Friendly") == 1


def test_match_importance_qualifier() -> None:
    # Pure qualifier with no continental keyword should score 2.
    assert match_importance_score("World Cup qualification") == 2


# ── Elo trend ─────────────────────────────────────────────────────────────────

def test_elo_trend_cold_start_returns_zero() -> None:
    state = make_elo_trend_state()
    assert get_elo_trend(state, "Brazil", 1500.0) == 0.0


def test_elo_trend_after_five_matches() -> None:
    state = make_elo_trend_state()
    for elo in [1480.0, 1490.0, 1500.0, 1510.0, 1520.0]:
        update_elo_trend(state, "Brazil", elo)
    # Now: history = [1480, 1490, 1500, 1510, 1520], current = 1530
    trend = get_elo_trend(state, "Brazil", 1530.0)
    assert trend == pytest.approx(1530.0 - 1480.0)


# ── Long-window form ──────────────────────────────────────────────────────────

def test_form_long_cold_start_returns_zeros() -> None:
    state = make_form_state_long()
    feats = get_form_features_long(state, "Brazil", "team_a")
    assert feats["team_a_points_last_10"] == 0.0
    assert feats["team_a_win_rate_last_10"] == 0.0


def test_form_long_ten_wins() -> None:
    state = make_form_state_long()
    for _ in range(10):
        update_form_long(state, "Brazil", 1)
    feats = get_form_features_long(state, "Brazil", "team_a")
    assert feats["team_a_points_last_10"] == 30.0
    assert feats["team_a_win_rate_last_10"] == pytest.approx(1.0)


# ── Long-window goals ─────────────────────────────────────────────────────────

def test_goal_long_cold_start_returns_zeros() -> None:
    state = make_goal_state_long()
    feats = get_goal_features_long(state, "Brazil", "team_a")
    assert feats["team_a_goals_scored_avg_last_10"] == 0.0


def test_goal_long_ten_matches_two_one() -> None:
    state = make_goal_state_long()
    for _ in range(10):
        update_goals_long(state, "Brazil", 2, 1)
    feats = get_goal_features_long(state, "Brazil", "team_a")
    assert feats["team_a_goals_scored_avg_last_10"] == pytest.approx(2.0)
    assert feats["team_a_goals_conceded_avg_last_10"] == pytest.approx(1.0)


# ── build_feature_table enriched schema ───────────────────────────────────────

_V2_EXTRA_COLUMNS = [
    "rest_days_a", "rest_days_b",
    "elo_trend_a", "elo_trend_b", "elo_abs_difference",
    "team_a_points_last_10", "team_a_win_rate_last_10",
    "team_b_points_last_10", "team_b_win_rate_last_10",
    "team_a_goals_scored_avg_last_10", "team_a_goals_conceded_avg_last_10",
    "team_b_goals_scored_avg_last_10", "team_b_goals_conceded_avg_last_10",
    "h2h_win_rate_a", "match_importance",
]


def test_build_v2_feature_table_has_extra_columns() -> None:
    matches = _make_toy_matches(12)
    features = build_feature_table(matches, enriched=True)
    for col in _V2_EXTRA_COLUMNS:
        assert col in features.columns, f"Missing v2 column: {col}"


def test_build_v1_feature_table_unchanged() -> None:
    """Calling build_feature_table without enriched=True must not add v2 columns."""
    matches = _make_toy_matches(12)
    features = build_feature_table(matches, enriched=False)
    for col in _V2_EXTRA_COLUMNS:
        assert col not in features.columns, f"v1 table should not have: {col}"


def test_build_v2_feature_table_no_leakage_elo() -> None:
    """First row must still use ELO_INITIAL for both teams in enriched mode."""
    from src.config import ELO_INITIAL
    matches = _make_toy_matches(12)
    features = build_feature_table(matches, enriched=True)
    first = features.iloc[0]
    assert first["team_a_elo"] == pytest.approx(float(ELO_INITIAL))
    assert first["team_b_elo"] == pytest.approx(float(ELO_INITIAL))


def test_build_v2_row_count_matches_input() -> None:
    matches = _make_toy_matches(12)
    features = build_feature_table(matches, enriched=True)
    assert len(features) == len(matches)


# ── Calibration and threshold diagnostics ────────────────────────────────────

def test_calibration_sweep_returns_all_methods() -> None:
    y_val = np.array([-1, 0, 1, -1, 0, 1])
    y_test = np.array([-1, 0, 1, 1])

    val_proba = np.array(
        [
            [0.70, 0.20, 0.10],
            [0.20, 0.60, 0.20],
            [0.10, 0.20, 0.70],
            [0.55, 0.30, 0.15],
            [0.25, 0.50, 0.25],
            [0.15, 0.25, 0.60],
        ]
    )
    test_proba = np.array(
        [
            [0.65, 0.20, 0.15],
            [0.15, 0.65, 0.20],
            [0.10, 0.25, 0.65],
            [0.20, 0.30, 0.50],
        ]
    )

    df = calibration_sweep(
        model_name="toy",
        y_val=y_val,
        val_probabilities=val_proba,
        y_test=y_test,
        test_probabilities=test_proba,
    )

    assert set(df["calibration_method"].tolist()) == {"none", "sigmoid", "isotonic"}
    assert {"val_log_loss", "test_log_loss", "val_ece", "test_ece"}.issubset(df.columns)


def test_apply_draw_threshold_prefers_draw_when_above_cutoff() -> None:
    proba = np.array(
        [
            [0.45, 0.30, 0.25],
            [0.30, 0.55, 0.15],
            [0.20, 0.20, 0.60],
        ]
    )
    preds = apply_draw_threshold(proba, draw_threshold=0.40)
    assert preds.tolist() == [-1, 0, 1]


def test_draw_threshold_sweep_returns_expected_grid() -> None:
    y_true = np.array([-1, 0, 1, 0])
    proba = np.array(
        [
            [0.60, 0.25, 0.15],
            [0.20, 0.55, 0.25],
            [0.15, 0.20, 0.65],
            [0.30, 0.45, 0.25],
        ]
    )
    thresholds = np.array([0.35, 0.45, 0.55])

    df = draw_threshold_sweep(
        model_name="toy",
        calibration_method="none",
        split_name="validation",
        y_true=y_true,
        probabilities=proba,
        thresholds=thresholds,
    )
    assert df["draw_threshold"].tolist() == [0.35, 0.45, 0.55]
    assert len(df) == len(thresholds)


# ── Rolling-window backtesting ───────────────────────────────────────────────

class _ToyAlwaysLossModel:
    def __init__(self, feature_columns: list[str]) -> None:
        self.feature_columns = feature_columns

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_ToyAlwaysLossModel":
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        out = np.zeros((n, 3), dtype=float)
        out[:, 0] = 0.8
        out[:, 1] = 0.1
        out[:, 2] = 0.1
        return out


def test_run_rolling_window_backtest_produces_folds() -> None:
    rows = []
    for year in range(2000, 2014):
        rows.append(
            {
                "date": pd.Timestamp(f"{year}-01-01"),
                "team_a": "A",
                "team_b": "B",
                "team_a_result": [-1, 0, 1][year % 3],
                "f1": float(year),
                "f2": float(year % 5),
            }
        )
    features = pd.DataFrame(rows)

    df = run_rolling_window_backtest(
        features=features,
        feature_columns=["f1", "f2"],
        model_factories={"toy": lambda cols: _ToyAlwaysLossModel(cols)},
        min_train_years=5,
        test_window_years=2,
        max_folds=3,
    )

    assert not df.empty
    assert set(df["model"].tolist()) == {"toy"}
    assert df["fold"].nunique() == 3
    assert {"accuracy", "macro_f1", "log_loss", "draw_recall"}.issubset(df.columns)


# ── GBM model interface ───────────────────────────────────────────────────────

lgb_pytest = pytest.importorskip("lightgbm")
xgb_pytest = pytest.importorskip("xgboost")
cb_pytest = pytest.importorskip("catboost")

from src.models.gbm_models import CatBoostClassifier, LightGBMClassifier, XGBoostClassifier  # noqa: E402


def _make_gbm_xy() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((60, 4)), columns=["f1", "f2", "f3", "f4"])
    y = np.array([0, 1, 2] * 20)
    return X, y


@pytest.mark.parametrize("ModelCls", [LightGBMClassifier, XGBoostClassifier, CatBoostClassifier])
def test_gbm_predict_proba_shape(ModelCls) -> None:
    X, y = _make_gbm_xy()
    model = ModelCls(feature_columns=["f1", "f2", "f3", "f4"])
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (60, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)


@pytest.mark.parametrize("ModelCls", [LightGBMClassifier, XGBoostClassifier, CatBoostClassifier])
def test_gbm_predict_project_labels(ModelCls) -> None:
    X, y = _make_gbm_xy()
    model = ModelCls(feature_columns=["f1", "f2", "f3", "f4"])
    model.fit(X, y)
    preds = model.predict(X)
    assert set(preds.tolist()).issubset({-1, 0, 1})


@pytest.mark.parametrize("ModelCls", [LightGBMClassifier, XGBoostClassifier, CatBoostClassifier])
def test_gbm_save_load_roundtrip(ModelCls, tmp_path) -> None:
    X, y = _make_gbm_xy()
    model = ModelCls(feature_columns=["f1", "f2", "f3", "f4"])
    model.fit(X, y)
    proba_before = model.predict_proba(X)

    output_dir = tmp_path / ModelCls.__name__
    model.save(output_dir)
    loaded = ModelCls.load(output_dir)
    proba_after = loaded.predict_proba(X)
    assert np.allclose(proba_before, proba_after)
