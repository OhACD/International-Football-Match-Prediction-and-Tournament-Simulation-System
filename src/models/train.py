"""Training utilities for Milestone 4 PyTorch experiments."""

from __future__ import annotations

import pickle
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from src.config import (
	IDENTIFIER_COLUMNS,
	PYTORCH_DEFAULT_BATCH_SIZE,
	PYTORCH_DEFAULT_LEARNING_RATE,
	PYTORCH_DEFAULT_WEIGHT_DECAY,
	PYTORCH_RANDOM_SEED,
)
from src.data.split_data import chronological_split, encode_project_labels, get_feature_columns
from src.evaluation.metrics import evaluate_predictions
from src.models.pytorch_dataset import MatchDataset


@dataclass(frozen=True)
class PreparedTorchData:
	"""Container for prepared splits, loaders, and metadata."""

	feature_columns: list[str]
	identifiers_test: pd.DataFrame
	y_train: pd.Series
	y_validation: pd.Series
	y_test: pd.Series
	train_loader: DataLoader
	validation_loader: DataLoader
	test_loader: DataLoader
	scaler: StandardScaler
	input_dim: int


@dataclass(frozen=True)
class TrainingResult:
	"""Training summary plus per-epoch logs."""

	history: list[dict]
	best_epoch: int
	best_validation_macro_f1: float
	best_validation_loss: float


def set_random_seed(seed: int = PYTORCH_RANDOM_SEED) -> None:
	"""Set deterministic seeds for numpy, python, and torch."""
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def prepare_torch_data(
	features: pd.DataFrame,
	batch_size: int = PYTORCH_DEFAULT_BATCH_SIZE,
) -> PreparedTorchData:
	"""Build chronological splits, scaler-transformed tensors, and DataLoaders."""
	split = chronological_split(features)
	feature_columns = get_feature_columns(features)

	X_train = split.train[feature_columns].to_numpy(dtype=float)
	X_validation = split.validation[feature_columns].to_numpy(dtype=float)
	X_test = split.test[feature_columns].to_numpy(dtype=float)

	y_train_encoded = encode_project_labels(split.train["team_a_result"].astype(int))
	y_validation_encoded = encode_project_labels(split.validation["team_a_result"].astype(int))
	y_test_encoded = encode_project_labels(split.test["team_a_result"].astype(int))

	scaler = StandardScaler()
	X_train_scaled = scaler.fit_transform(X_train)
	X_validation_scaled = scaler.transform(X_validation)
	X_test_scaled = scaler.transform(X_test)

	train_dataset = MatchDataset(X_train_scaled, y_train_encoded)
	validation_dataset = MatchDataset(X_validation_scaled, y_validation_encoded)
	test_dataset = MatchDataset(X_test_scaled, y_test_encoded)

	train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
	validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
	test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

	return PreparedTorchData(
		feature_columns=feature_columns,
		identifiers_test=split.test.loc[:, list(IDENTIFIER_COLUMNS)].copy(),
		y_train=split.train["team_a_result"].astype(int).copy(),
		y_validation=split.validation["team_a_result"].astype(int).copy(),
		y_test=split.test["team_a_result"].astype(int).copy(),
		train_loader=train_loader,
		validation_loader=validation_loader,
		test_loader=test_loader,
		scaler=scaler,
		input_dim=len(feature_columns),
	)


def _run_epoch(
	model: torch.nn.Module,
	dataloader: DataLoader,
	criterion: nn.Module,
	optimizer: torch.optim.Optimizer,
	device: torch.device,
) -> float:
	model.train()
	running_loss = 0.0
	sample_count = 0
	for features, labels in dataloader:
		features = features.to(device)
		labels = labels.to(device)

		optimizer.zero_grad()
		logits = model(features)
		loss = criterion(logits, labels)
		loss.backward()
		optimizer.step()

		batch_size = labels.shape[0]
		running_loss += float(loss.item()) * batch_size
		sample_count += int(batch_size)
	return running_loss / max(sample_count, 1)


def _evaluate_validation(
	model: torch.nn.Module,
	dataloader: DataLoader,
	criterion: nn.Module,
	y_validation_project: pd.Series,
	device: torch.device,
) -> tuple[float, dict]:
	model.eval()
	running_loss = 0.0
	sample_count = 0
	probability_batches: list[np.ndarray] = []
	with torch.no_grad():
		for features, labels in dataloader:
			features = features.to(device)
			labels = labels.to(device)
			logits = model(features)
			loss = criterion(logits, labels)
			probabilities = torch.softmax(logits, dim=1)

			batch_size = labels.shape[0]
			running_loss += float(loss.item()) * batch_size
			sample_count += int(batch_size)
			probability_batches.append(probabilities.cpu().numpy())

	merged_probabilities = np.vstack(probability_batches)
	if merged_probabilities.shape[0] != len(y_validation_project):
		raise ValueError("Validation probability rows do not match validation labels.")
	metrics = evaluate_predictions(
		y_true=y_validation_project,
		probabilities=merged_probabilities,
		model_name="pytorch_validation",
	)
	validation_loss = running_loss / max(sample_count, 1)
	return validation_loss, metrics


def save_scaler(scaler: StandardScaler, output_path: Path) -> None:
	"""Persist StandardScaler fitted on training split only."""
	output_path.parent.mkdir(parents=True, exist_ok=True)
	with output_path.open("wb") as handle:
		pickle.dump(scaler, handle)


def train_model(
	model: torch.nn.Module,
	train_loader: DataLoader,
	validation_loader: DataLoader,
	y_validation_project: pd.Series,
	checkpoint_path: Path,
	epochs: int,
	learning_rate: float = PYTORCH_DEFAULT_LEARNING_RATE,
	weight_decay: float = PYTORCH_DEFAULT_WEIGHT_DECAY,
	label_smoothing: float = 0.0,
	class_weights: torch.Tensor | None = None,
	device: torch.device | None = None,
) -> TrainingResult:
	"""Train model for fixed epochs and save best checkpoint by validation macro F1."""
	if device is None:
		device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
	model = model.to(device)

	criterion = nn.CrossEntropyLoss(
		weight=class_weights.to(device) if class_weights is not None else None,
		label_smoothing=label_smoothing,
	)
	optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

	history: list[dict] = []
	best_metric = -1.0
	best_epoch = 0
	best_validation_loss = float("inf")

	for epoch in range(1, epochs + 1):
		train_loss = _run_epoch(
			model=model,
			dataloader=train_loader,
			criterion=criterion,
			optimizer=optimizer,
			device=device,
		)
		validation_loss, validation_metrics = _evaluate_validation(
			model=model,
			dataloader=validation_loader,
			criterion=criterion,
			y_validation_project=y_validation_project,
			device=device,
		)

		validation_macro_f1 = float(validation_metrics["macro_f1"])
		history.append(
			{
				"epoch": epoch,
				"train_loss": train_loss,
				"validation_loss": validation_loss,
				"validation_macro_f1": validation_macro_f1,
				"validation_accuracy": float(validation_metrics["accuracy"]),
				"validation_log_loss": float(validation_metrics["log_loss"]),
				"validation_draw_recall": float(validation_metrics["draw_recall"]),
			}
		)

		if validation_macro_f1 > best_metric:
			best_metric = validation_macro_f1
			best_epoch = epoch
			best_validation_loss = validation_loss
			torch.save(
				{
					"epoch": epoch,
					"model_state_dict": model.state_dict(),
					"optimizer_state_dict": optimizer.state_dict(),
					"best_validation_macro_f1": best_metric,
					"best_validation_loss": best_validation_loss,
				},
				checkpoint_path,
			)

	return TrainingResult(
		history=history,
		best_epoch=best_epoch,
		best_validation_macro_f1=best_metric,
		best_validation_loss=best_validation_loss,
	)
