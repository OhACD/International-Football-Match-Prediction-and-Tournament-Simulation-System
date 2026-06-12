"""Unit tests for Milestone 4 PyTorch dataset/model/training utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.models.pytorch_dataset import MatchDataset
from src.models.pytorch_model import FeedForwardClassifier
from src.models.train import prepare_torch_data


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


def test_match_dataset_shapes() -> None:
    features = np.random.randn(8, 5).astype(np.float32)
    labels = np.array([0, 1, 2, 0, 1, 2, 0, 1], dtype=np.int64)
    dataset = MatchDataset(features=features, labels=labels)

    sample_x, sample_y = dataset[0]
    assert len(dataset) == 8
    assert tuple(sample_x.shape) == (5,)
    assert sample_y.dtype == torch.long


def test_feedforward_forward_shape() -> None:
    model = FeedForwardClassifier(input_dim=10, hidden_dim_1=64, hidden_dim_2=32, dropout=0.3)
    batch = torch.randn(4, 10)
    logits = model(batch)
    assert tuple(logits.shape) == (4, 3)


def test_prepare_torch_data_outputs_loaders_and_scaler() -> None:
    prepared = prepare_torch_data(_make_feature_frame(), batch_size=2)

    assert prepared.input_dim > 0
    assert len(prepared.feature_columns) == prepared.input_dim
    assert len(prepared.identifiers_test) == len(prepared.y_test)

    train_batch_x, train_batch_y = next(iter(prepared.train_loader))
    assert train_batch_x.dtype == torch.float32
    assert train_batch_y.dtype == torch.long
    assert set(prepared.y_train.unique().tolist()).issubset({-1, 0, 1})
