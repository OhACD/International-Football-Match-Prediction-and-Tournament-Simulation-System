"""Prediction helpers for PyTorch match outcome models."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.split_data import decode_model_labels


def predict_probabilities(
	model: torch.nn.Module,
	dataloader: DataLoader,
	device: torch.device,
) -> np.ndarray:
	"""Return per-class probabilities in model label order [0, 1, 2]."""
	model.eval()
	probability_batches: list[np.ndarray] = []
	with torch.no_grad():
		for features, _labels in dataloader:
			logits = model(features.to(device))
			probabilities = torch.softmax(logits, dim=1)
			probability_batches.append(probabilities.cpu().numpy())
	if not probability_batches:
		return np.empty((0, 3), dtype=float)
	return np.vstack(probability_batches)


def predict_labels(
	model: torch.nn.Module,
	dataloader: DataLoader,
	device: torch.device,
) -> np.ndarray:
	"""Return predicted labels in project label space [-1, 0, 1]."""
	probabilities = predict_probabilities(model=model, dataloader=dataloader, device=device)
	model_labels = np.argmax(probabilities, axis=1)
	return decode_model_labels(model_labels)
