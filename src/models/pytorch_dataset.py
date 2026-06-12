"""Dataset helpers for Milestone 4 PyTorch training."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class MatchDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Simple tensor dataset for match features and encoded labels."""

    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        if len(features) != len(labels):
            raise ValueError("Features and labels must have the same number of rows.")
        self.features = torch.as_tensor(np.asarray(features, dtype=np.float32).copy())
        self.labels = torch.as_tensor(np.asarray(labels, dtype=np.int64).copy())

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]
