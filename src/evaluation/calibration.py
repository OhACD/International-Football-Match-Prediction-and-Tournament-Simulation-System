"""Probability calibration and threshold diagnostics for Milestone 5.5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config import LABEL_ORDER
from src.evaluation.metrics import evaluate_predictions


def _normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
	clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-8, 1.0)
	row_sums = clipped.sum(axis=1, keepdims=True)
	row_sums = np.where(row_sums <= 0.0, 1.0, row_sums)
	return clipped / row_sums


def _multiclass_brier_score(y_true: np.ndarray, probabilities: np.ndarray, label_order: tuple[int, int, int]) -> float:
	label_to_index = {label: idx for idx, label in enumerate(label_order)}
	one_hot = np.zeros_like(probabilities, dtype=float)
	for row_idx, label in enumerate(y_true):
		one_hot[row_idx, label_to_index[int(label)]] = 1.0
	return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def _expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, label_order: tuple[int, int, int], n_bins: int = 10) -> float:
	predicted_indices = np.argmax(probabilities, axis=1)
	confidence = probabilities[np.arange(len(probabilities)), predicted_indices]
	predicted_labels = np.asarray(label_order, dtype=int)[predicted_indices]
	correctness = (predicted_labels == y_true).astype(float)

	ece = 0.0
	bins = np.linspace(0.0, 1.0, n_bins + 1)
	for left, right in zip(bins[:-1], bins[1:]):
		if right == 1.0:
			mask = (confidence >= left) & (confidence <= right)
		else:
			mask = (confidence >= left) & (confidence < right)
		if not mask.any():
			continue
		bucket_acc = correctness[mask].mean()
		bucket_conf = confidence[mask].mean()
		ece += abs(bucket_acc - bucket_conf) * float(mask.mean())
	return float(ece)


@dataclass(frozen=True)
class ProbabilityCalibrator:
	method: str
	models: list[object | None]
	label_order: tuple[int, int, int] = LABEL_ORDER


def fit_probability_calibrator(
	method: str,
	val_probabilities: np.ndarray,
	y_val: np.ndarray,
	label_order: tuple[int, int, int] = LABEL_ORDER,
) -> ProbabilityCalibrator:
	val_proba = _normalize_probabilities(val_probabilities)
	y_true = np.asarray(y_val, dtype=int)

	if method == "none":
		return ProbabilityCalibrator(method="none", models=[], label_order=label_order)

	models: list[object | None] = []
	for idx, label in enumerate(label_order):
		target = (y_true == label).astype(int)
		raw = val_proba[:, idx]

		# Degenerate fold for this class: keep identity mapping.
		if target.sum() == 0 or target.sum() == len(target):
			models.append(None)
			continue

		if method == "sigmoid":
			lr = LogisticRegression(solver="lbfgs", random_state=42)
			lr.fit(raw.reshape(-1, 1), target)
			models.append(lr)
		elif method == "isotonic":
			iso = IsotonicRegression(out_of_bounds="clip")
			iso.fit(raw, target)
			models.append(iso)
		else:
			raise ValueError(f"Unsupported calibration method: {method}")

	return ProbabilityCalibrator(method=method, models=models, label_order=label_order)


def apply_probability_calibrator(calibrator: ProbabilityCalibrator, probabilities: np.ndarray) -> np.ndarray:
	proba = _normalize_probabilities(probabilities)
	if calibrator.method == "none":
		return proba

	calibrated = np.zeros_like(proba, dtype=float)
	for idx, model in enumerate(calibrator.models):
		raw = proba[:, idx]
		if model is None:
			calibrated[:, idx] = raw
		elif calibrator.method == "sigmoid":
			calibrated[:, idx] = model.predict_proba(raw.reshape(-1, 1))[:, 1]
		elif calibrator.method == "isotonic":
			calibrated[:, idx] = model.predict(raw)
		else:
			raise ValueError(f"Unsupported calibration method: {calibrator.method}")

	return _normalize_probabilities(calibrated)


def calibration_sweep(
	model_name: str,
	y_val: np.ndarray,
	val_probabilities: np.ndarray,
	y_test: np.ndarray,
	test_probabilities: np.ndarray,
	methods: tuple[str, ...] = ("none", "sigmoid", "isotonic"),
	label_order: tuple[int, int, int] = LABEL_ORDER,
) -> pd.DataFrame:
	rows: list[dict] = []
	y_val_arr = np.asarray(y_val, dtype=int)
	y_test_arr = np.asarray(y_test, dtype=int)

	for method in methods:
		calibrator = fit_probability_calibrator(method, val_probabilities, y_val_arr, label_order=label_order)
		val_cal = apply_probability_calibrator(calibrator, val_probabilities)
		test_cal = apply_probability_calibrator(calibrator, test_probabilities)

		val_metrics = evaluate_predictions(y_val_arr, val_cal, model_name, label_order=label_order)
		test_metrics = evaluate_predictions(y_test_arr, test_cal, model_name, label_order=label_order)

		rows.append(
			{
				"model": model_name,
				"calibration_method": method,
				"val_accuracy": float(val_metrics["accuracy"]),
				"val_macro_f1": float(val_metrics["macro_f1"]),
				"val_log_loss": float(val_metrics["log_loss"]),
				"val_draw_recall": float(val_metrics["draw_recall"]),
				"val_brier": _multiclass_brier_score(y_val_arr, val_cal, label_order),
				"val_ece": _expected_calibration_error(y_val_arr, val_cal, label_order),
				"test_accuracy": float(test_metrics["accuracy"]),
				"test_macro_f1": float(test_metrics["macro_f1"]),
				"test_log_loss": float(test_metrics["log_loss"]),
				"test_draw_recall": float(test_metrics["draw_recall"]),
				"test_brier": _multiclass_brier_score(y_test_arr, test_cal, label_order),
				"test_ece": _expected_calibration_error(y_test_arr, test_cal, label_order),
			}
		)

	return pd.DataFrame(rows)


def apply_draw_threshold(
	probabilities: np.ndarray,
	draw_threshold: float,
	label_order: tuple[int, int, int] = LABEL_ORDER,
) -> np.ndarray:
	probs = _normalize_probabilities(probabilities)
	loss_idx = label_order.index(-1)
	draw_idx = label_order.index(0)
	win_idx = label_order.index(1)

	predictions = np.empty(len(probs), dtype=int)
	for idx, row in enumerate(probs):
		if row[draw_idx] >= draw_threshold:
			predictions[idx] = 0
			continue
		predictions[idx] = -1 if row[loss_idx] >= row[win_idx] else 1
	return predictions


def draw_threshold_sweep(
	model_name: str,
	calibration_method: str,
	split_name: str,
	y_true: np.ndarray,
	probabilities: np.ndarray,
	thresholds: np.ndarray,
) -> pd.DataFrame:
	y = np.asarray(y_true, dtype=int)
	rows: list[dict] = []

	for threshold in thresholds:
		y_pred = apply_draw_threshold(probabilities, float(threshold))
		rows.append(
			{
				"model": model_name,
				"calibration_method": calibration_method,
				"split": split_name,
				"draw_threshold": float(threshold),
				"accuracy": float(accuracy_score(y, y_pred)),
				"macro_f1": float(f1_score(y, y_pred, labels=[-1, 0, 1], average="macro", zero_division=0)),
				"draw_recall": float(recall_score(y, y_pred, labels=[0], average=None, zero_division=0)[0]),
				"draw_precision": float(precision_score(y, y_pred, labels=[0], average=None, zero_division=0)[0]),
				"predicted_draw_rate": float((y_pred == 0).mean()),
			}
		)

	return pd.DataFrame(rows)


def select_best_draw_threshold(validation_threshold_df: pd.DataFrame) -> float:
	if validation_threshold_df.empty:
		raise ValueError("Validation threshold DataFrame is empty.")
	ranked = validation_threshold_df.sort_values(
		by=["macro_f1", "draw_recall", "accuracy", "draw_threshold"],
		ascending=[False, False, False, True],
	)
	return float(ranked.iloc[0]["draw_threshold"])
