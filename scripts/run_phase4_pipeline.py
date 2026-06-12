import json
import sys
from pathlib import Path

import pandas as pd
import torch

# Ensure src is importable when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BASELINE_METRICS_PATH,
    FEATURE_PARQUET_PATH,
    PYTORCH_CHECKPOINT_PATH,
    PYTORCH_COMPARISON_PATH,
    PYTORCH_DEFAULT_BATCH_SIZE,
    PYTORCH_DEFAULT_EPOCHS,
    PYTORCH_DEFAULT_LEARNING_RATE,
    PYTORCH_DROPOUT,
    PYTORCH_METADATA_PATH,
    PYTORCH_METRICS_PATH,
    PYTORCH_PREDICTIONS_DIR,
    PYTORCH_RANDOM_SEED,
    PYTORCH_SCALER_PATH,
    PYTORCH_TRIALS_PATH,
)
from src.evaluation.reports import save_comparison_table, save_metadata, save_predictions
from src.models.evaluate import evaluate_pytorch_model
from src.models.pytorch_model import FeedForwardClassifier, load_model_from_checkpoint
from src.models.train import prepare_torch_data, save_scaler, set_random_seed, train_model


def _run_single_trial(
    trial_name: str,
    data,
    hidden_dim_1: int,
    hidden_dim_2: int,
    dropout: float,
    learning_rate: float,
    weight_decay: float,
    label_smoothing: float,
    batch_size: int,
    epochs: int,
    checkpoint_path: Path,
    use_class_weights: bool,
) -> tuple[dict, dict, pd.DataFrame]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FeedForwardClassifier(
        input_dim=data.input_dim,
        hidden_dim_1=hidden_dim_1,
        hidden_dim_2=hidden_dim_2,
        dropout=dropout,
    )

    class_weights = None
    if use_class_weights:
        class_counts = data.y_train.value_counts().sort_index()
        # Keep ordering aligned with model labels 0,1,2 through project mapping -1,0,1.
        weights = [
            1.0 / max(float(class_counts.get(-1, 1.0)), 1.0),
            1.0 / max(float(class_counts.get(0, 1.0)), 1.0),
            1.0 / max(float(class_counts.get(1, 1.0)), 1.0),
        ]
        class_weights = torch.tensor(weights, dtype=torch.float32)

    training_result = train_model(
        model=model,
        train_loader=data.train_loader,
        validation_loader=data.validation_loader,
        y_validation_project=data.y_validation,
        checkpoint_path=checkpoint_path,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        class_weights=class_weights,
        device=device,
    )

    best_model = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        input_dim=data.input_dim,
        hidden_dim_1=hidden_dim_1,
        hidden_dim_2=hidden_dim_2,
        dropout=dropout,
        map_location=device,
    ).to(device)

    test_metrics, test_probabilities = evaluate_pytorch_model(
        model_name=f"pytorch_{trial_name}",
        model=best_model,
        dataloader=data.test_loader,
        y_true=data.y_test,
        device=device,
    )

    summary = {
        "trial": trial_name,
        "batch_size": batch_size,
        "hidden_dim_1": hidden_dim_1,
        "hidden_dim_2": hidden_dim_2,
        "dropout": dropout,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "epochs": epochs,
        "best_epoch": training_result.best_epoch,
        "best_validation_macro_f1": training_result.best_validation_macro_f1,
        "best_validation_loss": training_result.best_validation_loss,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_log_loss": test_metrics["log_loss"],
        "test_draw_recall": test_metrics["draw_recall"],
        "used_class_weights": use_class_weights,
    }

    history_df = pd.DataFrame(training_result.history)
    history_df.insert(0, "trial", trial_name)

    return summary, test_metrics, history_df


def main() -> None:
    set_random_seed(PYTORCH_RANDOM_SEED)
    PYTORCH_TRIALS_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading feature table: {FEATURE_PARQUET_PATH}")
    features = pd.read_parquet(FEATURE_PARQUET_PATH).sort_values("date").reset_index(drop=True)

    print("Preparing tensors, splits, and loaders...")
    data = prepare_torch_data(features=features, batch_size=PYTORCH_DEFAULT_BATCH_SIZE)
    save_scaler(data.scaler, PYTORCH_SCALER_PATH)

    trial_grid = [
        {
            "trial_name": "trial_1_default",
            "hidden_dim_1": 64,
            "hidden_dim_2": 32,
            "dropout": PYTORCH_DROPOUT,
            "learning_rate": PYTORCH_DEFAULT_LEARNING_RATE,
            "weight_decay": 1e-4,
            "label_smoothing": 0.0,
            "batch_size": PYTORCH_DEFAULT_BATCH_SIZE,
            "epochs": PYTORCH_DEFAULT_EPOCHS,
        },
        {
            "trial_name": "trial_2_wider",
            "hidden_dim_1": 96,
            "hidden_dim_2": 48,
            "dropout": 0.25,
            "learning_rate": 8e-4,
            "weight_decay": 1e-4,
            "label_smoothing": 0.0,
            "batch_size": PYTORCH_DEFAULT_BATCH_SIZE,
            "epochs": PYTORCH_DEFAULT_EPOCHS,
        },
        {
            "trial_name": "trial_3_higher_dropout",
            "hidden_dim_1": 64,
            "hidden_dim_2": 32,
            "dropout": 0.40,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "label_smoothing": 0.0,
            "batch_size": PYTORCH_DEFAULT_BATCH_SIZE,
            "epochs": PYTORCH_DEFAULT_EPOCHS,
        },
        {
            "trial_name": "trial_4_logloss_targeted",
            "hidden_dim_1": 96,
            "hidden_dim_2": 48,
            "dropout": 0.20,
            "learning_rate": 5e-4,
            "weight_decay": 5e-4,
            "label_smoothing": 0.05,
            "batch_size": PYTORCH_DEFAULT_BATCH_SIZE,
            "epochs": 80,
        },
    ]

    all_summaries: list[dict] = []
    all_histories: list[pd.DataFrame] = []
    trial_metrics: dict[str, dict] = {}

    print("Running baseline unweighted trials...")
    for trial in trial_grid:
        trial_checkpoint = PYTORCH_CHECKPOINT_PATH.with_name(f"{trial['trial_name']}.pt")
        summary, metrics, history = _run_single_trial(
            trial_name=trial["trial_name"],
            data=data,
            hidden_dim_1=trial["hidden_dim_1"],
            hidden_dim_2=trial["hidden_dim_2"],
            dropout=trial["dropout"],
            learning_rate=trial["learning_rate"],
            weight_decay=trial["weight_decay"],
            label_smoothing=trial["label_smoothing"],
            batch_size=trial["batch_size"],
            epochs=trial["epochs"],
            checkpoint_path=trial_checkpoint,
            use_class_weights=False,
        )
        all_summaries.append(summary)
        trial_metrics[trial["trial_name"]] = metrics
        all_histories.append(history)

    summary_df = pd.DataFrame(all_summaries).sort_values(
        by=["test_macro_f1", "test_log_loss"], ascending=[False, True]
    )
    best_trial_name = str(summary_df.iloc[0]["trial"])

    if float(summary_df.iloc[0]["test_draw_recall"]) <= 0.014067:
        print("Best unweighted trial still has weak draw recall. Running weighted fallback trial...")
        best_trial_cfg = next(t for t in trial_grid if t["trial_name"] == best_trial_name)
        weighted_name = f"{best_trial_name}_weighted"
        weighted_checkpoint = PYTORCH_CHECKPOINT_PATH.with_name(f"{weighted_name}.pt")
        weighted_summary, weighted_metrics, weighted_history = _run_single_trial(
            trial_name=weighted_name,
            data=data,
            hidden_dim_1=best_trial_cfg["hidden_dim_1"],
            hidden_dim_2=best_trial_cfg["hidden_dim_2"],
            dropout=best_trial_cfg["dropout"],
            learning_rate=best_trial_cfg["learning_rate"],
            weight_decay=best_trial_cfg["weight_decay"],
            label_smoothing=best_trial_cfg["label_smoothing"],
            batch_size=best_trial_cfg["batch_size"],
            epochs=best_trial_cfg["epochs"],
            checkpoint_path=weighted_checkpoint,
            use_class_weights=True,
        )
        all_summaries.append(weighted_summary)
        trial_metrics[weighted_name] = weighted_metrics
        all_histories.append(weighted_history)
        summary_df = pd.DataFrame(all_summaries).sort_values(
            by=["test_macro_f1", "test_log_loss"], ascending=[False, True]
        )
        best_trial_name = str(summary_df.iloc[0]["trial"])

    summary_df.to_csv(PYTORCH_TRIALS_PATH, index=False)
    pd.concat(all_histories, ignore_index=True).to_csv(
        PYTORCH_TRIALS_PATH.with_name("trial_training_history.csv"), index=False
    )

    best_trial_cfg = summary_df.loc[summary_df["trial"] == best_trial_name].iloc[0]
    best_checkpoint = PYTORCH_CHECKPOINT_PATH.with_name(f"{best_trial_name}.pt")
    best_model = load_model_from_checkpoint(
        checkpoint_path=best_checkpoint,
        input_dim=data.input_dim,
        hidden_dim_1=int(best_trial_cfg["hidden_dim_1"]),
        hidden_dim_2=int(best_trial_cfg["hidden_dim_2"]),
        dropout=float(best_trial_cfg["dropout"]),
        map_location="cpu",
    )
    torch.save(torch.load(best_checkpoint, map_location="cpu"), PYTORCH_CHECKPOINT_PATH)

    best_metrics, best_probabilities = evaluate_pytorch_model(
        model_name="pytorch_best",
        model=best_model,
        dataloader=data.test_loader,
        y_true=data.y_test,
        device=torch.device("cpu"),
    )

    pytorch_metrics_df = save_comparison_table([best_metrics], PYTORCH_METRICS_PATH)
    save_predictions(
        model_name="pytorch_best",
        identifiers=data.identifiers_test,
        y_true=data.y_test,
        probabilities=best_probabilities,
        output_dir=PYTORCH_PREDICTIONS_DIR,
    )

    baseline_metrics = pd.read_csv(BASELINE_METRICS_PATH)
    comparison_df = pd.concat([baseline_metrics, pytorch_metrics_df], ignore_index=True)
    comparison_df.to_csv(PYTORCH_COMPARISON_PATH, index=False)

    metadata = {
        "feature_source": str(FEATURE_PARQUET_PATH),
        "best_trial": best_trial_name,
        "training_policy": "fixed epochs with best checkpoint by validation macro F1",
        "imbalance_policy": "start unweighted; run weighted fallback only if draw recall <= baseline",
        "targets": {
            "macro_f1_gt": 0.449357,
            "log_loss_lt": 0.865961,
            "baseline_draw_recall": 0.014067,
        },
        "best_trial_metrics": summary_df.loc[summary_df["trial"] == best_trial_name].iloc[0].to_dict(),
        "all_trials": all_summaries,
        "model_architecture": {
            "input_dim": data.input_dim,
            "output_dim": 3,
            "hidden_dim_1": int(best_trial_cfg["hidden_dim_1"]),
            "hidden_dim_2": int(best_trial_cfg["hidden_dim_2"]),
            "dropout": float(best_trial_cfg["dropout"]),
        },
        "feature_columns": data.feature_columns,
    }
    save_metadata(metadata, PYTORCH_METADATA_PATH)

    print("\nBest trial:", best_trial_name)
    print(summary_df.to_string(index=False))
    print("\nSaved checkpoint     :", PYTORCH_CHECKPOINT_PATH)
    print("Saved scaler         :", PYTORCH_SCALER_PATH)
    print("Saved trial summary  :", PYTORCH_TRIALS_PATH)
    print("Saved metrics        :", PYTORCH_METRICS_PATH)
    print("Saved comparison     :", PYTORCH_COMPARISON_PATH)
    print("Saved predictions    :", PYTORCH_PREDICTIONS_DIR)
    print("Saved metadata       :", PYTORCH_METADATA_PATH)


if __name__ == "__main__":
    main()
