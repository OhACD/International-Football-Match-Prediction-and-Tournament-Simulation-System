"""Milestone 5 accuracy-uplift pipeline.

Builds the enriched v2 feature set, trains four models side-by-side (logistic
regression as anchor plus LightGBM, XGBoost, CatBoost), evaluates each on
the same held-out test split, and writes a unified leaderboard.

Usage:
    python scripts/run_phase5_pipeline.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure src imports resolve when running directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FEATURE_V2_PARQUET_PATH,
    IDENTIFIER_COLUMNS,
    M5_ARTIFACTS_DIR,
    M5_CALIBRATION_SWEEP_PATH,
    M5_DRAW_THRESHOLD_PATH,
    M5_LEADERBOARD_PATH,
    M5_METADATA_PATH,
    M5_PREDICTIONS_DIR,
    M5_RANDOM_SEED,
    M5_ROLLING_BACKTEST_PATH,
    PYTORCH_COMPARISON_PATH,
)
from src.data.split_data import chronological_split, encode_project_labels, get_feature_columns
from src.evaluation.backtesting import run_rolling_window_backtest
from src.evaluation.calibration import (
    apply_probability_calibrator,
    calibration_sweep,
    draw_threshold_sweep,
    fit_probability_calibrator,
    select_best_draw_threshold,
)
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.reports import save_comparison_table, save_metadata, save_predictions
from src.features.build_features import build_feature_table, save_v2_feature_table
from src.models.gbm_models import CatBoostClassifier, LightGBMClassifier, XGBoostClassifier
from src.models.sklearn_model import LogisticRegressionBaseline


def main() -> None:
    import random

    random.seed(M5_RANDOM_SEED)
    np.random.seed(M5_RANDOM_SEED)

    M5_PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    M5_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Build / reload v2 feature table ────────────────────────────────────
    if FEATURE_V2_PARQUET_PATH.exists():
        print(f"Loading cached v2 features: {FEATURE_V2_PARQUET_PATH}")
        features = pd.read_parquet(FEATURE_V2_PARQUET_PATH).sort_values("date").reset_index(drop=True)
    else:
        print("Building enriched (v2) feature table...")
        features = build_feature_table(enriched=True)
        save_v2_feature_table(features)

    feature_columns = get_feature_columns(features)
    print(f"  Rows: {len(features)} | Features: {len(feature_columns)}")

    # ── 2. Chronological split ────────────────────────────────────────────────
    split = chronological_split(features)

    train_X = split.train[feature_columns]
    train_y_enc = encode_project_labels(split.train["team_a_result"].astype(int))

    val_X = split.validation[feature_columns]
    val_y = split.validation["team_a_result"].astype(int).to_numpy()

    test_X = split.test[feature_columns]
    test_y = split.test["team_a_result"].astype(int).to_numpy()
    test_ids = split.test.loc[:, list(IDENTIFIER_COLUMNS)].copy()

    print(f"  Train: {len(split.train)} | Val: {len(split.validation)} | Test: {len(split.test)}")

    # ── 3. Model suite ────────────────────────────────────────────────────────
    # Logistic uses its own internal StandardScaler (same design as M3).
    # GBMs are scale-invariant and receive raw features.
    model_suite = [
        ("logistic_v2",  LogisticRegressionBaseline(feature_columns=feature_columns)),
        ("lightgbm_v2",  LightGBMClassifier(feature_columns=feature_columns)),
        ("xgboost_v2",   XGBoostClassifier(feature_columns=feature_columns)),
        ("catboost_v2",  CatBoostClassifier(feature_columns=feature_columns)),
    ]

    metrics_list: list[dict] = []
    calibration_rows: list[pd.DataFrame] = []
    threshold_rows: list[pd.DataFrame] = []
    threshold_grid = np.linspace(0.20, 0.55, 15)

    for name, model in model_suite:
        print(f"\n  [{name}] training...")
        model.fit(train_X, train_y_enc)

        val_proba = model.predict_proba(val_X)
        test_proba = model.predict_proba(test_X)
        metrics = evaluate_predictions(test_y, test_proba, name)
        metrics_list.append(metrics)

        cal_df = calibration_sweep(
            model_name=name,
            y_val=val_y,
            val_probabilities=val_proba,
            y_test=test_y,
            test_probabilities=test_proba,
        )
        calibration_rows.append(cal_df)

        for method in ("none", "sigmoid", "isotonic"):
            calibrator = fit_probability_calibrator(method, val_proba, val_y)
            val_cal = apply_probability_calibrator(calibrator, val_proba)
            test_cal = apply_probability_calibrator(calibrator, test_proba)

            val_threshold_df = draw_threshold_sweep(
                model_name=name,
                calibration_method=method,
                split_name="validation",
                y_true=val_y,
                probabilities=val_cal,
                thresholds=threshold_grid,
            )
            best_threshold = select_best_draw_threshold(val_threshold_df)
            val_threshold_df["best_on_validation"] = np.isclose(
                val_threshold_df["draw_threshold"],
                best_threshold,
                atol=1e-12,
            )

            test_threshold_df = draw_threshold_sweep(
                model_name=name,
                calibration_method=method,
                split_name="test",
                y_true=test_y,
                probabilities=test_cal,
                thresholds=threshold_grid,
            )
            test_threshold_df["best_on_validation"] = np.isclose(
                test_threshold_df["draw_threshold"],
                best_threshold,
                atol=1e-12,
            )

            threshold_rows.extend([val_threshold_df, test_threshold_df])

        save_predictions(
            model_name=name,
            identifiers=test_ids,
            y_true=test_y,
            probabilities=test_proba,
            output_dir=M5_PREDICTIONS_DIR,
        )
        model.save(M5_ARTIFACTS_DIR / name)

        print(
            f"    accuracy={metrics['accuracy']:.4f}  macro_f1={metrics['macro_f1']:.4f}"
            f"  log_loss={metrics['log_loss']:.4f}  draw_recall={metrics['draw_recall']:.4f}"
        )

    # ── 4. Leaderboard ────────────────────────────────────────────────────────
    leaderboard = save_comparison_table(metrics_list, M5_LEADERBOARD_PATH)
    leaderboard_sorted = leaderboard.sort_values("accuracy", ascending=False).reset_index(drop=True)

    calibration_sweep_df = pd.concat(calibration_rows, ignore_index=True).sort_values(
        ["model", "val_log_loss", "test_log_loss"],
        ascending=[True, True, True],
    )
    calibration_sweep_df.to_csv(M5_CALIBRATION_SWEEP_PATH, index=False)

    draw_threshold_df = pd.concat(threshold_rows, ignore_index=True).sort_values(
        ["model", "calibration_method", "split", "draw_threshold"],
        ascending=[True, True, True, True],
    )
    draw_threshold_df.to_csv(M5_DRAW_THRESHOLD_PATH, index=False)

    backtest_models = {
        "logistic_v2": lambda cols: LogisticRegressionBaseline(feature_columns=cols),
        "lightgbm_v2": lambda cols: LightGBMClassifier(feature_columns=cols),
        "xgboost_v2": lambda cols: XGBoostClassifier(feature_columns=cols),
        "catboost_v2": lambda cols: CatBoostClassifier(feature_columns=cols),
    }
    rolling_backtest_df = run_rolling_window_backtest(
        features=features,
        feature_columns=feature_columns,
        model_factories=backtest_models,
        min_train_years=20,
        test_window_years=2,
        max_folds=4,
    ).sort_values(["fold", "accuracy"], ascending=[True, False])
    rolling_backtest_df.to_csv(M5_ROLLING_BACKTEST_PATH, index=False)

    # ── 5. M4 reference delta ─────────────────────────────────────────────────
    m4_best_acc: float | None = None
    if PYTORCH_COMPARISON_PATH.exists():
        m4_df = pd.read_csv(PYTORCH_COMPARISON_PATH)
        m4_best_acc = float(m4_df["accuracy"].max())

    # ── 6. Metadata ───────────────────────────────────────────────────────────
    metadata = {
        "feature_source": str(FEATURE_V2_PARQUET_PATH),
        "n_features": len(feature_columns),
        "feature_columns": feature_columns,
        "split": {
            "train_rows": len(split.train),
            "validation_rows": len(split.validation),
            "test_rows": len(split.test),
        },
        "m4_reference_best_accuracy": m4_best_acc,
        "models": [m["model"] for m in metrics_list],
        "leaderboard": leaderboard_sorted.to_dict(orient="records"),
        "calibration_sweep_path": str(M5_CALIBRATION_SWEEP_PATH),
        "draw_threshold_path": str(M5_DRAW_THRESHOLD_PATH),
        "rolling_backtest_path": str(M5_ROLLING_BACKTEST_PATH),
        "rolling_backtest_summary": (
            rolling_backtest_df.groupby("model")[["accuracy", "macro_f1", "log_loss", "draw_recall"]]
            .mean()
            .reset_index()
            .to_dict(orient="records")
        ),
    }
    save_metadata(metadata, M5_METADATA_PATH)

    # ── 7. Summary ────────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("Milestone 5 leaderboard (sorted by accuracy):")
    print(leaderboard_sorted.to_string(index=False))

    best_m5 = leaderboard_sorted.iloc[0]
    print(f"\nBest M5 model : {best_m5['model']}")
    print(f"  accuracy    : {best_m5['accuracy']:.4f}")
    print(f"  macro_f1    : {best_m5['macro_f1']:.4f}")
    print(f"  log_loss    : {best_m5['log_loss']:.4f}")
    print(f"  draw_recall : {best_m5['draw_recall']:.4f}")

    if m4_best_acc is not None:
        delta = float(best_m5["accuracy"]) - m4_best_acc
        sign = "+" if delta >= 0 else ""
        print(f"\nAccuracy delta vs M4 best ({m4_best_acc:.4f}) : {sign}{delta:.4f}")

    print("\nSaved leaderboard  :", M5_LEADERBOARD_PATH)
    print("Saved calibration  :", M5_CALIBRATION_SWEEP_PATH)
    print("Saved thresholds   :", M5_DRAW_THRESHOLD_PATH)
    print("Saved backtests    :", M5_ROLLING_BACKTEST_PATH)
    print("Saved predictions  :", M5_PREDICTIONS_DIR)
    print("Saved artifacts    :", M5_ARTIFACTS_DIR)
    print("Saved metadata     :", M5_METADATA_PATH)
    print("=" * 72)


if __name__ == "__main__":
    main()
