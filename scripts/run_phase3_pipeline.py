import sys
from pathlib import Path

import pandas as pd

# Ensure `src` is importable when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BASELINE_METADATA_PATH,
    BASELINE_METRICS_PATH,
    BASELINE_PREDICTIONS_DIR,
    FEATURE_PARQUET_PATH,
    IDENTIFIER_COLUMNS,
    LOGISTIC_ARTIFACT_DIR,
)
from src.data.split_data import (
    chronological_split,
    encode_project_labels,
    get_feature_columns,
)
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.reports import save_comparison_table, save_metadata, save_predictions
from src.models.baseline import EloBaseline, MajorityClassBaseline
from src.models.sklearn_model import LogisticRegressionBaseline


def main() -> None:
    print(f"Loading feature table: {FEATURE_PARQUET_PATH}")
    features = pd.read_parquet(FEATURE_PARQUET_PATH).sort_values("date").reset_index(drop=True)

    split = chronological_split(features)
    feature_columns = get_feature_columns(features)

    train_X = split.train[feature_columns]
    train_y = split.train["team_a_result"].astype(int)
    validation_X = split.validation[feature_columns]
    validation_y = split.validation["team_a_result"].astype(int)
    test_X = split.test[feature_columns]
    test_y = split.test["team_a_result"].astype(int)
    test_identifiers = split.test.loc[:, list(IDENTIFIER_COLUMNS)]

    metrics: list[dict] = []

    majority = MajorityClassBaseline().fit(train_y)
    majority_test_probabilities = majority.predict_proba(test_X)
    metrics.append(evaluate_predictions(test_y, majority_test_probabilities, "majority_baseline"))
    save_predictions(
        model_name="majority_baseline",
        identifiers=test_identifiers,
        y_true=test_y,
        probabilities=majority_test_probabilities,
        output_dir=BASELINE_PREDICTIONS_DIR,
    )

    elo = EloBaseline().fit(train_y)
    elo_test_probabilities = elo.predict_proba(test_X)
    metrics.append(evaluate_predictions(test_y, elo_test_probabilities, "elo_baseline"))
    save_predictions(
        model_name="elo_baseline",
        identifiers=test_identifiers,
        y_true=test_y,
        probabilities=elo_test_probabilities,
        output_dir=BASELINE_PREDICTIONS_DIR,
    )

    logistic = LogisticRegressionBaseline(feature_columns=feature_columns)
    logistic.fit(train_X, encode_project_labels(train_y))
    logistic.save(LOGISTIC_ARTIFACT_DIR)

    logistic_validation_probabilities = logistic.predict_proba(validation_X)
    validation_metrics = evaluate_predictions(
        validation_y,
        logistic_validation_probabilities,
        "logistic_regression_validation",
    )
    logistic_test_probabilities = logistic.predict_proba(test_X)
    metrics.append(evaluate_predictions(test_y, logistic_test_probabilities, "logistic_regression"))
    save_predictions(
        model_name="logistic_regression",
        identifiers=test_identifiers,
        y_true=test_y,
        probabilities=logistic_test_probabilities,
        output_dir=BASELINE_PREDICTIONS_DIR,
    )

    comparison = save_comparison_table(metrics, BASELINE_METRICS_PATH)
    metadata = {
        "feature_source": str(FEATURE_PARQUET_PATH),
        "feature_columns": feature_columns,
        "label_policy": {
            "project_labels": {-1: "team_a_loss", 0: "draw", 1: "team_a_win"},
            "model_labels": {0: -1, 1: 0, 2: 1},
            "note": "Trainable models remap labels to 0,1,2 internally and convert back for reporting.",
        },
        "scaling_policy": "StandardScaler fit on train split only; saved with logistic regression artifacts.",
        "split_policy": {
            "train": "year < 2014",
            "validation": "2014 <= year <= 2018",
            "test": "year >= 2019",
            "train_rows": len(split.train),
            "validation_rows": len(split.validation),
            "test_rows": len(split.test),
        },
        "logistic_validation_metrics": validation_metrics,
    }
    save_metadata(metadata, BASELINE_METADATA_PATH)

    print("\nBaseline comparison (test split):")
    print(comparison.to_string(index=False))
    print("\nSaved metrics      :", BASELINE_METRICS_PATH)
    print("Saved predictions  :", BASELINE_PREDICTIONS_DIR)
    print("Saved metadata     :", BASELINE_METADATA_PATH)
    print("Saved logreg model :", LOGISTIC_ARTIFACT_DIR)


if __name__ == "__main__":
    main()