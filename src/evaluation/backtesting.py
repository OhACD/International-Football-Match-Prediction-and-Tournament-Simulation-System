"""Time-aware rolling-window backtesting for Milestone 5.5."""

from __future__ import annotations

from typing import Callable

import pandas as pd

from src.data.split_data import encode_project_labels
from src.evaluation.metrics import evaluate_predictions


def _rolling_test_starts(
    years: list[int],
    min_train_years: int,
    test_window_years: int,
    max_folds: int,
) -> list[int]:
    starts: list[int] = []
    for start_year in years:
        train_years = [y for y in years if y < start_year]
        test_years = [y for y in years if start_year <= y < start_year + test_window_years]
        if len(train_years) < min_train_years or not test_years:
            continue
        starts.append(start_year)
    return starts[-max_folds:]


def run_rolling_window_backtest(
    features: pd.DataFrame,
    feature_columns: list[str],
    model_factories: dict[str, Callable[[list[str]], object]],
    min_train_years: int = 20,
    test_window_years: int = 2,
    max_folds: int = 4,
) -> pd.DataFrame:
    years = sorted(pd.to_datetime(features["date"]).dt.year.unique().tolist())
    starts = _rolling_test_starts(years, min_train_years=min_train_years, test_window_years=test_window_years, max_folds=max_folds)

    if not starts:
        raise ValueError("No valid rolling-window folds could be created with current settings.")

    rows: list[dict] = []
    date_years = pd.to_datetime(features["date"]).dt.year

    for fold_idx, start_year in enumerate(starts, start=1):
        end_year = start_year + test_window_years - 1
        train = features.loc[date_years < start_year].copy()
        test = features.loc[(date_years >= start_year) & (date_years <= end_year)].copy()

        if train.empty or test.empty:
            continue

        train_x = train[feature_columns]
        train_y = encode_project_labels(train["team_a_result"].astype(int))
        test_x = test[feature_columns]
        test_y = test["team_a_result"].astype(int)

        for model_name, make_model in model_factories.items():
            model = make_model(feature_columns)
            model.fit(train_x, train_y)
            probabilities = model.predict_proba(test_x)
            metrics = evaluate_predictions(test_y, probabilities, model_name)

            rows.append(
                {
                    "model": model_name,
                    "fold": fold_idx,
                    "train_end_year": int(start_year - 1),
                    "test_start_year": int(start_year),
                    "test_end_year": int(end_year),
                    "train_rows": int(len(train)),
                    "test_rows": int(len(test)),
                    "accuracy": float(metrics["accuracy"]),
                    "macro_f1": float(metrics["macro_f1"]),
                    "log_loss": float(metrics["log_loss"]),
                    "draw_recall": float(metrics["draw_recall"]),
                }
            )

    return pd.DataFrame(rows)
