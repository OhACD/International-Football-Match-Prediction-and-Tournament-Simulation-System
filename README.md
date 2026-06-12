# World Cup Match Intelligence System

Reproducible machine learning pipeline for international football match outcome prediction and World Cup simulation.

## Current focus

Milestone 5.5 completed and Phase 6 evaluation/visualization is now implemented (pipeline + notebook outputs).

## Quick start

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

1. Run the Phase 1 pipeline:

```bash
python scripts/run_phase1_pipeline.py
```

1. Run the Phase 2 feature pipeline:

```bash
python scripts/run_phase2_pipeline.py
```

1. Run the Phase 3 baseline pipeline:

```bash
python scripts/run_phase3_pipeline.py
```

1. Run the Phase 4 PyTorch pipeline:

```bash
python scripts/run_phase4_pipeline.py
```

1. Run the Phase 5 uplift pipeline:

```bash
python scripts/run_phase5_pipeline.py
```

1. Run the Phase 5 audit pipeline:

```bash
python scripts/run_phase5_audit.py
```

1. Run the Phase 6 evaluation visualization pipeline:

```bash
python scripts/run_phase6_pipeline.py
```

1. Open the Phase 6 evaluation notebook:

```bash
jupyter notebook notebooks/02_phase6_evaluation.ipynb
```

1. Open the first notebook:

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

## Data source

Canonical raw input for Phase 1:

- `dataset/archive/results.csv`

## Output artifacts

- `data/processed/matches_clean.parquet`
- `data/processed/matches_clean.csv`
- `data/processed/features.parquet`
- `data/processed/features.csv`
- `data/processed/baselines/baseline_metrics.csv`
- `data/processed/baselines/predictions/*.csv`
- `data/processed/pytorch/best_model.pt`
- `data/processed/pytorch/scaler.pkl`
- `data/processed/pytorch/trial_results.csv`
- `data/processed/pytorch/trial_training_history.csv`
- `data/processed/pytorch/pytorch_metrics.csv`
- `data/processed/pytorch/pytorch_vs_baselines.csv`
- `data/processed/pytorch/predictions/pytorch_best.csv`
- `data/processed/pytorch/pytorch_metadata.json`
- `data/processed/features_v2.parquet`
- `data/processed/features_v2.csv`
- `data/processed/milestone5/leaderboard.csv`
- `data/processed/milestone5/calibration_sweep.csv`
- `data/processed/milestone5/draw_threshold_sweep.csv`
- `data/processed/milestone5/rolling_window_backtest.csv`
- `data/processed/milestone5/predictions/*.csv`
- `data/processed/milestone5/artifacts/*`
- `data/processed/milestone5/metadata.json`
- `data/processed/milestone5/audit/audit_summary.csv`
- `data/processed/milestone5/audit/per_class_metrics.csv`
- `data/processed/milestone5/audit/confidence_buckets.csv`
- `data/processed/milestone5/audit/context_slices.csv`
- `data/processed/milestone5/audit/audit_metadata.json`
- `reports/figures/phase6/model_comparison.png`
- `reports/figures/phase6/per_class_recall_heatmap.png`
- `reports/figures/phase6/confidence_reliability.png`
- `reports/figures/phase6/calibration_sweep_test.png`
- `reports/figures/phase6/context_slices.png`
- `reports/figures/phase6/rolling_backtest.png`
- `reports/phase6_evaluation_summary.md`
- `reports/phase6/high_confidence_wrong_summary.csv`
- `reports/phase6/major_upsets_summary.csv`
- `reports/phase6/high_confidence_wrong_detail.csv`
- `reports/phase6/major_upsets_detail.csv`
- `reports/phase6/production_recommendation_table.csv`

## Milestone 3 notes

- The project label space stays `-1 = loss`, `0 = draw`, `1 = win`.
- Trainable models remap labels to `0, 1, 2` internally for compatibility with neural-network losses.
- Logistic regression uses train-fit-only standardization, and its scaler/model artifacts are saved for reuse.

## Milestone 4 notes

- Training split policy is unchanged: train years < 2014, validation 2014-2018, test >= 2019.
- Feedforward model predicts 3 logits for project outcomes (loss, draw, win).
- Best checkpoint selection uses validation macro F1.
- Trial tuning writes all candidate results to `data/processed/pytorch/trial_results.csv`.

## Milestone 5 notes

- Feature set v2 includes 35 leakage-safe features (v1 + rest, H2H, Elo trend, long-window form/goals, match importance).
- Model suite includes logistic regression (anchor), LightGBM, XGBoost, and CatBoost.
- Accuracy-first ranking is used for the leaderboard.
- Audit script recomputes metrics from prediction CSVs and verifies leaderboard consistency.
- Rolling-window backtesting now evaluates model stability across recent temporal folds.
- Calibration sweep now reports `none`, `sigmoid`, and `isotonic` calibration for validation/test.
- Draw-threshold sweep now reports draw policy trade-offs across threshold grid values.

Latest M5 leaderboard snapshot (test split):

- catboost_v2: accuracy 0.6072, macro_f1 0.4527, log_loss 0.8636, draw_recall 0.0165
- logistic_v2: accuracy 0.6035, macro_f1 0.4470, log_loss 0.8648, draw_recall 0.0135
- xgboost_v2: accuracy 0.6020, macro_f1 0.4612, log_loss 0.8690, draw_recall 0.0355
- lightgbm_v2: accuracy 0.5988, macro_f1 0.4711, log_loss 0.8777, draw_recall 0.0618

## How to read results

1. Open `data/processed/milestone5/leaderboard.csv` for top-line Phase 5 comparison.
2. Use `data/processed/milestone5/rolling_window_backtest.csv` to inspect stability across recent temporal folds.
3. Use `data/processed/milestone5/calibration_sweep.csv` to compare calibration methods by validation/test log loss, ECE, and Brier score.
4. Use `data/processed/milestone5/draw_threshold_sweep.csv` to inspect draw-policy trade-offs and selected validation threshold.
5. Use `data/processed/milestone5/audit/audit_summary.csv` to verify stored metrics are reproduced from raw predictions.
6. Use `data/processed/milestone5/audit/per_class_metrics.csv` to inspect class-level precision/recall/F1.
7. Use `data/processed/milestone5/audit/confidence_buckets.csv` to inspect confidence vs realized accuracy.
8. Use `data/processed/milestone5/audit/context_slices.csv` to inspect behavior by match importance, neutral venue, and tournament flags.
9. Use `data/processed/milestone5/predictions/*.csv` for per-match predicted probabilities and outcomes.

## Phase 6 status

Phase 6 implementation status (2026-06-12):

- Core figures are generated by `scripts/run_phase6_pipeline.py` into `reports/figures/phase6/`.
- Notebook-first workflow is provided in `notebooks/02_phase6_evaluation.ipynb`.
- High-confidence wrong-prediction and major-upset summaries are exported to `reports/phase6/`.
- Current recommendation snapshot:
  - Best accuracy and best log loss: `catboost_v2`
  - Best macro F1 and best draw recall: `lightgbm_v2`

High-confidence wrong predictions (confidence >= 0.80):

- `lightgbm_v2`: 224
- `xgboost_v2`: 193
- `logistic_v2`: 162
- `catboost_v2`: 156

Major upset errors (|elo_difference| >= 120):

- `xgboost_v2`: 1139
- `lightgbm_v2`: 1130
- `logistic_v2`: 1128
- `catboost_v2`: 1127

External context research note:

- Feasibility assessment for odds/rankings/lineup proxies is documented in `../worldcup_ml_obsidian_vault/12_Research/External Context Data Feasibility.md`.

## Cleanup Pass Checklist

- Ensure legacy placeholders and unused imports are removed across scripts and models.
- Ensure all new outputs are under `data/processed/milestone5/` with consistent naming.
- Ensure script-level argument support and logging consistency before plotting/external-data expansion.
