"""Evaluation helpers for fitted sklearn and PyTorch models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import evaluate_predictions
from src.models.predict import predict_probabilities


def evaluate_model(model_name: str, model: object, X: pd.DataFrame, y_true: pd.Series) -> dict:
	"""Evaluate a fitted sklearn-style model using predicted probabilities."""
	probabilities = model.predict_proba(X)
	return evaluate_predictions(y_true=y_true, probabilities=probabilities, model_name=model_name)


def evaluate_pytorch_model(
	model_name: str,
	model: torch.nn.Module,
	dataloader: DataLoader,
	y_true: pd.Series,
	device: torch.device,
) -> tuple[dict, np.ndarray]:
	"""Evaluate a fitted PyTorch model and return metrics with probabilities."""
	probabilities = predict_probabilities(model=model, dataloader=dataloader, device=device)
	metrics = evaluate_predictions(y_true=y_true, probabilities=probabilities, model_name=model_name)
	return metrics, probabilities
