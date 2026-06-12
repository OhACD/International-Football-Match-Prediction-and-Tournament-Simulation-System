"""Tests for Milestone 3 split, baselines, metrics, and artifact helpers."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.split_data import (
    chronological_split,
    decode_model_labels,
    encode_project_labels,
    get_feature_columns,
)
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.reports import save_comparison_table, save_metadata, save_predictions
from src.models.baseline import EloBaseline, MajorityClassBaseline
from src.models.sklearn_model import LogisticRegressionBaseline


def _make_feature_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2012-01-01",
                    "2013-06-01",
                    "2014-03-01",
                    "2016-07-01",
                    "2019-02-01",
                    "2020-08-01",
                    "2021-09-01",
                    "2022-11-01",
                    "2023-04-01",
                ]
            ),
            "team_a": ["A", "B", "C", "D", "E", "F", "G", "H", "I"],
            "team_b": ["J", "K", "L", "M", "N", "O", "P", "Q", "R"],
            "team_a_elo": [1500, 1520, 1490, 1510, 1550, 1600, 1580, 1475, 1625],
            "team_b_elo": [1500, 1480, 1510, 1490, 1500, 1540, 1560, 1505, 1575],
            "elo_difference": [0, 40, -20, 20, 50, 60, 20, -30, 50],
            "team_a_points_last_5": [0, 3, 6, 9, 12, 15, 12, 6, 9],
            "team_a_win_rate_last_5": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.4, 0.6],
            "team_a_unbeaten_rate_last_5": [0.0, 0.2, 0.4, 0.8, 0.8, 1.0, 0.8, 0.4, 0.8],
            "team_b_points_last_5": [0, 3, 3, 6, 9, 12, 9, 6, 9],
            "team_b_win_rate_last_5": [0.0, 0.2, 0.2, 0.4, 0.6, 0.8, 0.6, 0.4, 0.6],
            "team_b_unbeaten_rate_last_5": [0.0, 0.2, 0.4, 0.4, 0.8, 0.8, 0.6, 0.4, 0.6],
            "team_a_goals_scored_avg_last_5": [0.0, 0.8, 1.0, 1.2, 1.4, 1.8, 1.4, 0.8, 1.6],
            "team_a_goals_conceded_avg_last_5": [0.0, 1.2, 1.0, 0.8, 0.8, 0.6, 0.8, 1.2, 0.6],
            "team_a_goal_difference_avg_last_5": [0.0, -0.4, 0.0, 0.4, 0.6, 1.2, 0.6, -0.4, 1.0],
            "team_b_goals_scored_avg_last_5": [0.0, 0.6, 0.8, 1.0, 1.2, 1.4, 1.2, 0.8, 1.0],
            "team_b_goals_conceded_avg_last_5": [0.0, 1.0, 1.0, 0.8, 0.8, 0.8, 1.0, 1.0, 0.8],
            "team_b_goal_difference_avg_last_5": [0.0, -0.4, -0.2, 0.2, 0.4, 0.6, 0.2, -0.2, 0.2],
            "neutral": [0, 1, 0, 1, 0, 1, 0, 1, 0],
            "is_world_cup": [0, 0, 0, 0, 1, 0, 0, 1, 0],
            "is_friendly": [1, 1, 0, 0, 0, 1, 0, 0, 1],
            "is_qualifier": [0, 0, 1, 1, 0, 0, 1, 0, 0],
            "is_continental": [0, 0, 0, 1, 0, 0, 1, 0, 0],
            "team_a_result": [-1, 0, 1, -1, 0, 1, 1, -1, 1],
        }
    )


def test_chronological_split_uses_fixed_year_boundaries() -> None:
    df = _make_feature_frame()
    split = chronological_split(df)

    assert len(split.train) == 2
    assert len(split.validation) == 2
    assert len(split.test) == 5
    assert split.train["date"].dt.year.max() < 2014
    assert split.validation["date"].dt.year.min() >= 2014
    assert split.test["date"].dt.year.min() >= 2019


def test_label_encoding_round_trip() -> None:
    labels = np.array([-1, 0, 1, -1, 1])
    encoded = encode_project_labels(labels)
    decoded = decode_model_labels(encoded)

    assert encoded.tolist() == [0, 1, 2, 0, 2]
    assert decoded.tolist() == labels.tolist()


def test_get_feature_columns_excludes_identifiers_and_target() -> None:
    feature_columns = get_feature_columns(_make_feature_frame())
    assert "date" not in feature_columns
    assert "team_a" not in feature_columns
    assert "team_b" not in feature_columns
    assert "team_a_result" not in feature_columns
    assert "elo_difference" in feature_columns


def test_majority_baseline_uses_training_priors() -> None:
    model = MajorityClassBaseline().fit(pd.Series([1, 1, 1, 0, -1]))
    probabilities = model.predict_proba(pd.DataFrame({"x": [0, 1, 2]}))

    assert probabilities.shape == (3, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert model.predict(pd.DataFrame({"x": [0]})).tolist() == [1]


def test_elo_baseline_prefers_stronger_team() -> None:
    model = EloBaseline().fit(pd.Series([-1, 0, 1, 1, 0, -1, 1]))
    probabilities = model.predict_proba(pd.DataFrame({"elo_difference": [120.0, 0.0, -120.0]}))

    assert probabilities.shape == (3, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities[0, 2] > probabilities[0, 0]
    assert probabilities[2, 0] > probabilities[2, 2]
    assert probabilities[1, 1] >= probabilities[0, 1]


def test_logistic_regression_baseline_predicts_probabilities() -> None:
    df = _make_feature_frame()
    feature_columns = get_feature_columns(df)
    split = chronological_split(df)

    model = LogisticRegressionBaseline(feature_columns=feature_columns)
    model.fit(split.train[feature_columns], encode_project_labels(split.train["team_a_result"]))
    probabilities = model.predict_proba(split.test[feature_columns])
    predictions = model.predict(split.test[feature_columns])

    assert probabilities.shape == (len(split.test), 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert set(predictions.tolist()).issubset({-1, 0, 1})


def test_evaluate_predictions_returns_required_metrics() -> None:
    y_true = pd.Series([-1, 0, 1])
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7],
        ]
    )

    metrics = evaluate_predictions(y_true, probabilities, "toy_model")

    assert metrics["model"] == "toy_model"
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["draw_recall"] == 1.0
    assert len(metrics["confusion_matrix"]) == 3


def test_report_helpers_write_outputs(tmp_path) -> None:
    identifiers = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "team_a": ["A", "B"],
            "team_b": ["C", "D"],
        }
    )
    y_true = pd.Series([-1, 1])
    probabilities = np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]])

    predictions_path = save_predictions(
        model_name="toy_model",
        identifiers=identifiers,
        y_true=y_true,
        probabilities=probabilities,
        output_dir=tmp_path / "predictions",
    )
    comparison = save_comparison_table(
        metrics=[
            {
                "model": "toy_model",
                "accuracy": 1.0,
                "macro_f1": 1.0,
                "log_loss": 0.1,
                "draw_recall": 1.0,
                "confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            }
        ],
        output_path=tmp_path / "baseline_metrics.csv",
    )
    save_metadata({"split": "toy"}, tmp_path / "baseline_metadata.json")

    assert predictions_path.exists()
    assert list(comparison.columns) == ["model", "accuracy", "macro_f1", "log_loss", "draw_recall"]
    assert json.loads((tmp_path / "baseline_metadata.json").read_text())["split"] == "toy"