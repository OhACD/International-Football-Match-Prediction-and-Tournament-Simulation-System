"""Baseline model implementations for Milestone 3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import LABEL_ORDER


def probabilities_to_labels(
	probabilities: np.ndarray, label_order: tuple[int, int, int] = LABEL_ORDER
) -> np.ndarray:
	"""Convert class probabilities into project-space labels."""
	indices = np.argmax(probabilities, axis=1)
	labels = np.asarray(label_order, dtype=int)
	return labels[indices]


@dataclass
class MajorityClassBaseline:
	"""Always predict the training-set class prior."""

	class_probabilities_: np.ndarray | None = None

	def fit(self, y_train: pd.Series | np.ndarray) -> "MajorityClassBaseline":
		y = pd.Series(y_train)
		priors = y.value_counts(normalize=True).reindex(LABEL_ORDER, fill_value=0.0)
		self.class_probabilities_ = priors.to_numpy(dtype=float)
		return self

	def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
		if self.class_probabilities_ is None:
			raise ValueError("MajorityClassBaseline must be fit before prediction.")
		n_rows = len(X)
		return np.tile(self.class_probabilities_, (n_rows, 1))

	def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
		return probabilities_to_labels(self.predict_proba(X))


@dataclass
class EloBaseline:
	"""Estimate result probabilities from pre-match Elo difference."""

	draw_prior_: float | None = None
	elo_column: str = "elo_difference"

	def fit(self, y_train: pd.Series | np.ndarray) -> "EloBaseline":
		y = pd.Series(y_train)
		self.draw_prior_ = float((y == 0).mean())
		return self

	@staticmethod
	def _expected_score(elo_difference: np.ndarray) -> np.ndarray:
		return 1.0 / (1.0 + np.power(10.0, -elo_difference / 400.0))

	def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
		if self.draw_prior_ is None:
			raise ValueError("EloBaseline must be fit before prediction.")
		if self.elo_column not in X.columns:
			raise KeyError(f"Missing Elo feature column: {self.elo_column}")

		elo_difference = X[self.elo_column].to_numpy(dtype=float)
		expected_win = self._expected_score(elo_difference)

		closeness = 1.0 - (2.0 * np.abs(expected_win - 0.5))
		closeness = np.clip(closeness, 0.0, 1.0)

		draw_prob = np.clip(self.draw_prior_ * closeness, 0.0, self.draw_prior_)
		remaining = 1.0 - draw_prob
		win_prob = expected_win * remaining
		loss_prob = (1.0 - expected_win) * remaining

		probabilities = np.column_stack([loss_prob, draw_prob, win_prob])
		probabilities /= probabilities.sum(axis=1, keepdims=True)
		return probabilities

	def predict(self, X: pd.DataFrame) -> np.ndarray:
		return probabilities_to_labels(self.predict_proba(X))
