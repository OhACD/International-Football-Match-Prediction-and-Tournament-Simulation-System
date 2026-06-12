"""PyTorch model definition and checkpoint helpers for Milestone 4."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class FeedForwardClassifier(nn.Module):
	"""Feedforward classifier with two hidden layers for 3-class outcomes."""

	def __init__(
		self,
		input_dim: int,
		hidden_dim_1: int = 64,
		hidden_dim_2: int = 32,
		dropout: float = 0.30,
		output_dim: int = 3,
	) -> None:
		super().__init__()
		self.network = nn.Sequential(
			nn.Linear(input_dim, hidden_dim_1),
			nn.ReLU(),
			nn.Dropout(dropout),
			nn.Linear(hidden_dim_1, hidden_dim_2),
			nn.ReLU(),
			nn.Dropout(dropout),
			nn.Linear(hidden_dim_2, output_dim),
		)

	def forward(self, inputs: torch.Tensor) -> torch.Tensor:
		return self.network(inputs)


def load_model_from_checkpoint(
	checkpoint_path: Path,
	input_dim: int,
	hidden_dim_1: int,
	hidden_dim_2: int,
	dropout: float,
	map_location: str | torch.device = "cpu",
) -> FeedForwardClassifier:
	"""Load a model and weights from a saved checkpoint."""
	checkpoint = torch.load(checkpoint_path, map_location=map_location)
	model = FeedForwardClassifier(
		input_dim=input_dim,
		hidden_dim_1=hidden_dim_1,
		hidden_dim_2=hidden_dim_2,
		dropout=dropout,
	)
	model.load_state_dict(checkpoint["model_state_dict"])
	return model
