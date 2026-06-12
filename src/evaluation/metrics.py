"""Shared model evaluation metrics for Milestone 3."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, recall_score

from src.config import LABEL_ORDER
from src.models.baseline import probabilities_to_labels


def evaluate_predictions(
	y_true: pd.Series | np.ndarray,
	probabilities: np.ndarray,
	model_name: str,
	label_order: tuple[int, int, int] = LABEL_ORDER,
) -> dict:
	"""Compute the shared Milestone 3 metrics on project-space labels."""
	y_true_array = np.asarray(y_true, dtype=int)
	y_pred = probabilities_to_labels(probabilities, label_order=label_order)
	recalls = recall_score(
		y_true_array,
		y_pred,
		labels=list(label_order),
		average=None,
		zero_division=0,
	)
	matrix = confusion_matrix(y_true_array, y_pred, labels=list(label_order))

	return {
		"model": model_name,
		"accuracy": float(accuracy_score(y_true_array, y_pred)),
		"macro_f1": float(f1_score(y_true_array, y_pred, average="macro", zero_division=0)),
		"log_loss": float(log_loss(y_true_array, probabilities, labels=list(label_order))),
		"draw_recall": float(recalls[1]),
		"confusion_matrix": matrix.tolist(),
	}
