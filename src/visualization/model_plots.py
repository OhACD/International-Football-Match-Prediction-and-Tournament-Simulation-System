"""Phase 6 model evaluation plotting utilities.

These helpers consume Milestone 5.5 CSV artifacts and export publication-ready
figures for evaluation and reporting.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

MODEL_ORDER = ["catboost_v2", "logistic_v2", "xgboost_v2", "lightgbm_v2"]
MODEL_COLORS = {
	"catboost_v2": "#1f77b4",
	"logistic_v2": "#ff7f0e",
	"xgboost_v2": "#2ca02c",
	"lightgbm_v2": "#d62728",
}


def _prepare_output_path(output_path: str | Path) -> Path:
	path = Path(output_path)
	path.parent.mkdir(parents=True, exist_ok=True)
	return path


def _ordered_models(models: list[str]) -> list[str]:
	known = [m for m in MODEL_ORDER if m in models]
	unknown = sorted([m for m in models if m not in MODEL_ORDER])
	return known + unknown


def plot_model_comparison(leaderboard_df: pd.DataFrame, output_path: str | Path) -> Path:
	"""Plot a compact 4-metric leaderboard comparison chart."""
	required = {"model", "accuracy", "macro_f1", "log_loss", "draw_recall"}
	missing = required - set(leaderboard_df.columns)
	if missing:
		raise ValueError(f"Missing columns in leaderboard_df: {sorted(missing)}")

	data = leaderboard_df.copy()
	data = data.sort_values("accuracy", ascending=False).reset_index(drop=True)
	models = data["model"].tolist()

	fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
	metrics = [
		("accuracy", "Accuracy", False),
		("macro_f1", "Macro F1", False),
		("log_loss", "Log Loss", True),
		("draw_recall", "Draw Recall", False),
	]

	for ax, (col, title, lower_better) in zip(axes, metrics):
		values = data[col].to_numpy(dtype=float)
		bars = ax.bar(models, values, color=[MODEL_COLORS.get(m, "#666") for m in models])
		best_idx = int(np.argmin(values) if lower_better else np.argmax(values))
		bars[best_idx].set_edgecolor("black")
		bars[best_idx].set_linewidth(1.2)
		ax.set_title(title)
		ax.tick_params(axis="x", rotation=30)
		ax.grid(axis="y", alpha=0.2)

	fig.suptitle("Phase 6: Model Comparison (Milestone 5.5 Artifacts)", fontsize=12)
	path = _prepare_output_path(output_path)
	fig.savefig(path, dpi=180)
	plt.close(fig)
	return path


def plot_per_class_heatmap(
	per_class_df: pd.DataFrame,
	output_path: str | Path,
	metric: str = "recall",
) -> Path:
	"""Plot per-class metric heatmap (models x classes)."""
	required = {"model", "label_name", metric}
	missing = required - set(per_class_df.columns)
	if missing:
		raise ValueError(f"Missing columns in per_class_df: {sorted(missing)}")

	class_order = ["team_a_loss", "draw", "team_a_win"]
	pivot = per_class_df.pivot(index="model", columns="label_name", values=metric)
	pivot = pivot.reindex(index=_ordered_models(pivot.index.tolist()))
	pivot = pivot.reindex(columns=class_order)

	fig, ax = plt.subplots(figsize=(7, 3.8), constrained_layout=True)
	arr = pivot.to_numpy(dtype=float)
	im = ax.imshow(arr, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
	ax.set_xticks(np.arange(len(pivot.columns)), labels=pivot.columns)
	ax.set_yticks(np.arange(len(pivot.index)), labels=pivot.index)
	ax.set_title(f"Per-Class {metric.replace('_', ' ').title()}")

	for i in range(arr.shape[0]):
		for j in range(arr.shape[1]):
			value = arr[i, j]
			text = "nan" if np.isnan(value) else f"{value:.3f}"
			ax.text(j, i, text, ha="center", va="center", color="black", fontsize=8)

	cbar = fig.colorbar(im, ax=ax)
	cbar.set_label(metric)

	path = _prepare_output_path(output_path)
	fig.savefig(path, dpi=180)
	plt.close(fig)
	return path


def plot_confidence_reliability(confidence_df: pd.DataFrame, output_path: str | Path) -> Path:
	"""Plot reliability-style confidence vs realized accuracy curves."""
	required = {"model", "bucket", "accuracy", "mean_confidence", "coverage"}
	missing = required - set(confidence_df.columns)
	if missing:
		raise ValueError(f"Missing columns in confidence_df: {sorted(missing)}")

	fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)

	models = _ordered_models(confidence_df["model"].unique().tolist())
	for model in models:
		part = confidence_df.loc[confidence_df["model"] == model].copy()
		part = part.sort_values("mean_confidence")
		axes[0].plot(
			part["mean_confidence"],
			part["accuracy"],
			marker="o",
			label=model,
			color=MODEL_COLORS.get(model, "#666"),
		)
		axes[1].plot(
			part["mean_confidence"],
			part["coverage"],
			marker="o",
			label=model,
			color=MODEL_COLORS.get(model, "#666"),
		)

	axes[0].plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1, alpha=0.6)
	axes[0].set_title("Reliability: Confidence vs Accuracy")
	axes[0].set_xlabel("Mean confidence")
	axes[0].set_ylabel("Realized accuracy")
	axes[0].grid(alpha=0.2)

	axes[1].set_title("Coverage by Confidence")
	axes[1].set_xlabel("Mean confidence")
	axes[1].set_ylabel("Coverage share")
	axes[1].grid(alpha=0.2)

	handles, labels = axes[0].get_legend_handles_labels()
	fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)

	path = _prepare_output_path(output_path)
	fig.savefig(path, dpi=180)
	plt.close(fig)
	return path


def plot_calibration_sweep(calibration_df: pd.DataFrame, output_path: str | Path, split: str = "test") -> Path:
	"""Plot calibration method tradeoffs by model."""
	metrics = ["log_loss", "ece", "brier", "accuracy"]
	expected_columns = {"model", "calibration_method"}
	expected_columns.update({f"{split}_{m}" for m in metrics})
	missing = expected_columns - set(calibration_df.columns)
	if missing:
		raise ValueError(f"Missing columns in calibration_df for split={split}: {sorted(missing)}")

	method_order = ["none", "sigmoid", "isotonic"]
	plot_df = calibration_df.copy()
	plot_df["calibration_method"] = pd.Categorical(
		plot_df["calibration_method"], categories=method_order, ordered=True
	)
	plot_df = plot_df.sort_values(["model", "calibration_method"])

	fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
	panels = [
		(axes[0, 0], f"{split}_log_loss", "Log Loss", True),
		(axes[0, 1], f"{split}_ece", "ECE", True),
		(axes[1, 0], f"{split}_brier", "Brier", True),
		(axes[1, 1], f"{split}_accuracy", "Accuracy", False),
	]

	models = _ordered_models(plot_df["model"].unique().tolist())
	for ax, col, title, _lower_better in panels:
		for model in models:
			part = plot_df.loc[plot_df["model"] == model]
			ax.plot(
				part["calibration_method"],
				part[col],
				marker="o",
				label=model,
				color=MODEL_COLORS.get(model, "#666"),
			)
		ax.set_title(title)
		ax.grid(alpha=0.2)

	handles, labels = axes[0, 0].get_legend_handles_labels()
	fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
	fig.suptitle(f"Calibration Sweep ({split.title()} Split)", fontsize=12)

	path = _prepare_output_path(output_path)
	fig.savefig(path, dpi=180)
	plt.close(fig)
	return path


def plot_context_slices(context_df: pd.DataFrame, output_path: str | Path) -> Path:
	"""Plot context-slice accuracy and draw-prediction behavior."""
	required = {"model", "slice", "accuracy", "draw_rate_true", "draw_rate_pred"}
	missing = required - set(context_df.columns)
	if missing:
		raise ValueError(f"Missing columns in context_df: {sorted(missing)}")

	imp = context_df[context_df["slice"].str.startswith("importance_")].copy()
	imp["importance"] = imp["slice"].str.replace("importance_", "", regex=False).astype(int)

	neutral = context_df[context_df["slice"].isin(["neutral_0", "neutral_1"])].copy()
	neutral["venue"] = neutral["slice"].map({"neutral_0": "non_neutral", "neutral_1": "neutral"})

	fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
	models = _ordered_models(context_df["model"] .unique().tolist())

	for model in models:
		p1 = imp[imp["model"] == model].sort_values("importance")
		p2 = neutral[neutral["model"] == model]
		color = MODEL_COLORS.get(model, "#666")

		axes[0, 0].plot(p1["importance"], p1["accuracy"], marker="o", color=color, label=model)
		axes[0, 1].plot(p1["importance"], p1["draw_rate_pred"], marker="o", color=color, label=model)
		axes[1, 0].plot(p2["venue"], p2["accuracy"], marker="o", color=color, label=model)
		axes[1, 1].plot(p2["venue"], p2["draw_rate_pred"], marker="o", color=color, label=model)

	axes[0, 0].set_title("Accuracy by Match Importance")
	axes[0, 1].set_title("Predicted Draw Rate by Match Importance")
	axes[1, 0].set_title("Accuracy by Venue Type")
	axes[1, 1].set_title("Predicted Draw Rate by Venue Type")

	for ax in axes.flat:
		ax.grid(alpha=0.2)

	handles, labels = axes[0, 0].get_legend_handles_labels()
	fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)

	path = _prepare_output_path(output_path)
	fig.savefig(path, dpi=180)
	plt.close(fig)
	return path


def plot_rolling_backtest(rolling_df: pd.DataFrame, output_path: str | Path) -> Path:
	"""Plot rolling-window stability for key metrics."""
	required = {"model", "fold", "accuracy", "macro_f1", "log_loss", "draw_recall"}
	missing = required - set(rolling_df.columns)
	if missing:
		raise ValueError(f"Missing columns in rolling_df: {sorted(missing)}")

	fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
	panels = [
		(axes[0, 0], "accuracy", "Accuracy"),
		(axes[0, 1], "macro_f1", "Macro F1"),
		(axes[1, 0], "log_loss", "Log Loss"),
		(axes[1, 1], "draw_recall", "Draw Recall"),
	]

	models = _ordered_models(rolling_df["model"].unique().tolist())
	for ax, metric, title in panels:
		for model in models:
			part = rolling_df[rolling_df["model"] == model].sort_values("fold")
			ax.plot(part["fold"], part[metric], marker="o", label=model, color=MODEL_COLORS.get(model, "#666"))
		ax.set_title(f"Rolling Backtest: {title}")
		ax.set_xlabel("Fold")
		ax.grid(alpha=0.2)

	handles, labels = axes[0, 0].get_legend_handles_labels()
	fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)

	path = _prepare_output_path(output_path)
	fig.savefig(path, dpi=180)
	plt.close(fig)
	return path


def generate_phase6_figures(m5_dir: str | Path, output_dir: str | Path) -> dict[str, Path]:
	"""Generate all core Phase 6 model evaluation figures from Milestone 5.5 artifacts."""
	m5_root = Path(m5_dir)
	out_root = Path(output_dir)
	out_root.mkdir(parents=True, exist_ok=True)

	leaderboard = pd.read_csv(m5_root / "leaderboard.csv")
	calibration = pd.read_csv(m5_root / "calibration_sweep.csv")
	rolling = pd.read_csv(m5_root / "rolling_window_backtest.csv")
	per_class = pd.read_csv(m5_root / "audit" / "per_class_metrics.csv")
	confidence = pd.read_csv(m5_root / "audit" / "confidence_buckets.csv")
	context = pd.read_csv(m5_root / "audit" / "context_slices.csv")

	generated = {
		"model_comparison": plot_model_comparison(leaderboard, out_root / "model_comparison.png"),
		"per_class_recall_heatmap": plot_per_class_heatmap(per_class, out_root / "per_class_recall_heatmap.png", metric="recall"),
		"confidence_reliability": plot_confidence_reliability(confidence, out_root / "confidence_reliability.png"),
		"calibration_sweep_test": plot_calibration_sweep(calibration, out_root / "calibration_sweep_test.png", split="test"),
		"context_slices": plot_context_slices(context, out_root / "context_slices.png"),
		"rolling_backtest": plot_rolling_backtest(rolling, out_root / "rolling_backtest.png"),
	}
	return generated
