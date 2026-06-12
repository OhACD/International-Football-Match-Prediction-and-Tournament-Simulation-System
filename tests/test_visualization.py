"""Smoke tests for Phase 6 visualization outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import M5_DIR
from src.visualization.model_plots import generate_phase6_figures


REQUIRED_INPUTS = [
    M5_DIR / "leaderboard.csv",
    M5_DIR / "calibration_sweep.csv",
    M5_DIR / "rolling_window_backtest.csv",
    M5_DIR / "audit" / "per_class_metrics.csv",
    M5_DIR / "audit" / "confidence_buckets.csv",
    M5_DIR / "audit" / "context_slices.csv",
]


def test_phase6_artifacts_exist() -> None:
    for path in REQUIRED_INPUTS:
        assert path.exists(), f"Missing required artifact: {path}"


def test_generate_phase6_figures_smoke(tmp_path: Path) -> None:
    outputs = generate_phase6_figures(M5_DIR, tmp_path)

    expected_keys = {
        "model_comparison",
        "per_class_recall_heatmap",
        "confidence_reliability",
        "calibration_sweep_test",
        "context_slices",
        "rolling_backtest",
    }
    assert set(outputs.keys()) == expected_keys

    for out_path in outputs.values():
        assert out_path.exists()
        assert out_path.stat().st_size > 0


def test_leaderboard_source_of_truth_has_expected_columns() -> None:
    leaderboard = pd.read_csv(M5_DIR / "leaderboard.csv")
    required = {"model", "accuracy", "macro_f1", "log_loss", "draw_recall"}
    assert required.issubset(set(leaderboard.columns))
