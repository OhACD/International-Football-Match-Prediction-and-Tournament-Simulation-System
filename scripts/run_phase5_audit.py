"""Milestone 5 metric audit and model-behavior analysis.

Recomputes metrics directly from saved prediction files and checks that they
match the stored leaderboard, then writes nuanced behavior views:
  - per-class precision/recall/f1/support
  - confidence bucket accuracy/coverage
  - tournament-context slices (importance + neutral)

Usage:
    python scripts/run_phase5_audit.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_V2_PARQUET_PATH, M5_DIR
from src.data.split_data import chronological_split
from src.evaluation.metrics import evaluate_predictions

PREDICTIONS_DIR = M5_DIR / "predictions"
LEADERBOARD_PATH = M5_DIR / "leaderboard.csv"
AUDIT_DIR = M5_DIR / "audit"
AUDIT_SUMMARY_PATH = AUDIT_DIR / "audit_summary.csv"
PER_CLASS_PATH = AUDIT_DIR / "per_class_metrics.csv"
CONFIDENCE_PATH = AUDIT_DIR / "confidence_buckets.csv"
SLICE_PATH = AUDIT_DIR / "context_slices.csv"
AUDIT_METADATA_PATH = AUDIT_DIR / "audit_metadata.json"

LABELS = [-1, 0, 1]
LABEL_NAMES = {-1: "team_a_loss", 0: "draw", 1: "team_a_win"}
EPS = 1e-6


def _load_test_context() -> pd.DataFrame:
    features = pd.read_parquet(FEATURE_V2_PARQUET_PATH).sort_values("date").reset_index(drop=True)
    split = chronological_split(features)
    context = split.test[
        ["date", "team_a", "team_b", "neutral", "is_world_cup", "is_friendly", "is_qualifier", "is_continental", "match_importance"]
    ].copy()
    context["date"] = pd.to_datetime(context["date"])
    # Some fixtures can appear twice with identical context keys/values.
    context = context.drop_duplicates(subset=["date", "team_a", "team_b"], keep="first")
    return context


def _proba_matrix(df: pd.DataFrame) -> np.ndarray:
    proba = df[["prob_team_a_loss", "prob_draw", "prob_team_a_win"]].to_numpy(dtype=float)
    row_sums = proba.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums <= 0.0, 1.0, row_sums)
    return proba / row_sums


def _confidence_rows(model: str, merged: pd.DataFrame) -> list[dict]:
    buckets = [0.0, 0.40, 0.50, 0.60, 0.70, 0.80, 1.01]
    labels = ["0.00-0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", "0.70-0.80", "0.80-1.00"]
    data = merged.copy()
    data["confidence"] = data[["prob_team_a_loss", "prob_draw", "prob_team_a_win"]].max(axis=1)
    data["correct"] = (data["y_true"] == data["y_pred"]).astype(int)
    data["confidence_bucket"] = pd.cut(data["confidence"], bins=buckets, labels=labels, right=False)

    rows = []
    total = len(data)
    for label in labels:
        part = data.loc[data["confidence_bucket"] == label]
        if part.empty:
            rows.append(
                {
                    "model": model,
                    "bucket": label,
                    "n": 0,
                    "coverage": 0.0,
                    "accuracy": np.nan,
                    "mean_confidence": np.nan,
                }
            )
            continue
        rows.append(
            {
                "model": model,
                "bucket": label,
                "n": int(len(part)),
                "coverage": float(len(part) / total),
                "accuracy": float(part["correct"].mean()),
                "mean_confidence": float(part["confidence"].mean()),
            }
        )
    return rows


def _slice_rows(model: str, merged: pd.DataFrame) -> list[dict]:
    rows = []

    def add_slice(name: str, frame: pd.DataFrame) -> None:
        if frame.empty:
            return
        rows.append(
            {
                "model": model,
                "slice": name,
                "n": int(len(frame)),
                "accuracy": float((frame["y_true"] == frame["y_pred"]).mean()),
                "draw_rate_true": float((frame["y_true"] == 0).mean()),
                "draw_rate_pred": float((frame["y_pred"] == 0).mean()),
            }
        )

    for importance in sorted(merged["match_importance"].dropna().unique().tolist()):
        add_slice(f"importance_{int(importance)}", merged.loc[merged["match_importance"] == importance])

    add_slice("neutral_0", merged.loc[merged["neutral"] == 0])
    add_slice("neutral_1", merged.loc[merged["neutral"] == 1])

    for flag in ["is_world_cup", "is_friendly", "is_qualifier", "is_continental"]:
        add_slice(f"{flag}_1", merged.loc[merged[flag] == 1])

    return rows


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    leaderboard = pd.read_csv(LEADERBOARD_PATH)
    test_context = _load_test_context()

    audit_rows: list[dict] = []
    per_class_rows: list[dict] = []
    confidence_rows: list[dict] = []
    slice_rows: list[dict] = []

    prediction_files = sorted(PREDICTIONS_DIR.glob("*.csv"))
    if not prediction_files:
        raise FileNotFoundError(f"No prediction files found in {PREDICTIONS_DIR}")

    for file_path in prediction_files:
        model = file_path.stem
        pred = pd.read_csv(file_path)
        pred["date"] = pd.to_datetime(pred["date"])

        proba = _proba_matrix(pred)
        metrics = evaluate_predictions(pred["y_true"].to_numpy(dtype=int), proba, model)
        lb_row = leaderboard.loc[leaderboard["model"] == model]
        if lb_row.empty:
            raise ValueError(f"Model {model} missing from leaderboard")
        lb = lb_row.iloc[0]

        deltas = {
            "delta_accuracy": float(metrics["accuracy"] - float(lb["accuracy"])),
            "delta_macro_f1": float(metrics["macro_f1"] - float(lb["macro_f1"])),
            "delta_log_loss": float(metrics["log_loss"] - float(lb["log_loss"])),
            "delta_draw_recall": float(metrics["draw_recall"] - float(lb["draw_recall"])),
        }
        matched = all(abs(v) <= EPS for v in deltas.values())

        audit_rows.append(
            {
                "model": model,
                "audited_accuracy": metrics["accuracy"],
                "audited_macro_f1": metrics["macro_f1"],
                "audited_log_loss": metrics["log_loss"],
                "audited_draw_recall": metrics["draw_recall"],
                **deltas,
                "matches_leaderboard": matched,
            }
        )

        precision, recall, f1, support = precision_recall_fscore_support(
            pred["y_true"].to_numpy(dtype=int),
            pred["y_pred"].to_numpy(dtype=int),
            labels=LABELS,
            zero_division=0,
        )
        for i, label in enumerate(LABELS):
            per_class_rows.append(
                {
                    "model": model,
                    "label": label,
                    "label_name": LABEL_NAMES[label],
                    "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1": float(f1[i]),
                    "support": int(support[i]),
                }
            )

        merged = pred.merge(test_context, on=["date", "team_a", "team_b"], how="left", validate="many_to_one")
        missing_context = int(merged["match_importance"].isna().sum())
        if missing_context != 0:
            raise ValueError(f"{model}: {missing_context} prediction rows missing context after merge")

        confidence_rows.extend(_confidence_rows(model, merged))
        slice_rows.extend(_slice_rows(model, merged))

    audit_df = pd.DataFrame(audit_rows).sort_values("audited_accuracy", ascending=False)
    per_class_df = pd.DataFrame(per_class_rows)
    confidence_df = pd.DataFrame(confidence_rows)
    slice_df = pd.DataFrame(slice_rows)

    audit_df.to_csv(AUDIT_SUMMARY_PATH, index=False)
    per_class_df.to_csv(PER_CLASS_PATH, index=False)
    confidence_df.to_csv(CONFIDENCE_PATH, index=False)
    slice_df.to_csv(SLICE_PATH, index=False)

    metadata = {
        "prediction_files": [p.name for p in prediction_files],
        "leaderboard_source": str(LEADERBOARD_PATH),
        "context_source": str(FEATURE_V2_PARQUET_PATH),
        "all_models_match_leaderboard": bool(audit_df["matches_leaderboard"].all()),
        "models": audit_df.to_dict(orient="records"),
    }
    AUDIT_METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str))

    print("=" * 72)
    print("Phase 5 Audit Summary")
    print(audit_df[["model", "audited_accuracy", "audited_macro_f1", "audited_log_loss", "audited_draw_recall", "matches_leaderboard"]].to_string(index=False))
    print("\nSaved audit summary   :", AUDIT_SUMMARY_PATH)
    print("Saved per-class stats :", PER_CLASS_PATH)
    print("Saved confidence bins :", CONFIDENCE_PATH)
    print("Saved context slices  :", SLICE_PATH)
    print("Saved audit metadata  :", AUDIT_METADATA_PATH)
    print("=" * 72)


if __name__ == "__main__":
    main()
