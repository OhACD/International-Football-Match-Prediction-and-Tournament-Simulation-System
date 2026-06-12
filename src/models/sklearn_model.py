"""Scikit-learn baseline models and persistence helpers."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.config import MODEL_LABEL_ORDER, MODEL_TO_LABEL


@dataclass
class LogisticRegressionBaseline:
	"""Multiclass logistic regression with train-only feature scaling."""

	feature_columns: list[str]
	scaler: StandardScaler = field(default_factory=StandardScaler)
	model: LogisticRegression = field(
		default_factory=lambda: LogisticRegression(max_iter=1000, solver="lbfgs")
	)

	def fit(
		self, X_train: pd.DataFrame, y_train: pd.Series | np.ndarray
	) -> "LogisticRegressionBaseline":
		train_matrix = X_train[self.feature_columns].to_numpy(dtype=float)
		scaled = self.scaler.fit_transform(train_matrix)
		self.model.fit(scaled, np.asarray(y_train, dtype=int))
		return self

	def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
		matrix = X[self.feature_columns].to_numpy(dtype=float)
		scaled = self.scaler.transform(matrix)
		raw = self.model.predict_proba(scaled)
		classes = [int(label) for label in self.model.classes_]
		full = np.zeros((raw.shape[0], len(MODEL_LABEL_ORDER)), dtype=float)
		for source_idx, class_label in enumerate(classes):
			full[:, class_label] = raw[:, source_idx]
		return full

	def predict(self, X: pd.DataFrame) -> np.ndarray:
		predictions = self.model.predict(self.scaler.transform(X[self.feature_columns].to_numpy(dtype=float)))
		return np.asarray([MODEL_TO_LABEL[int(label)] for label in predictions], dtype=int)

	def save(self, output_dir: Path) -> None:
		output_dir.mkdir(parents=True, exist_ok=True)
		with (output_dir / "scaler.pkl").open("wb") as handle:
			pickle.dump(self.scaler, handle)
		with (output_dir / "model.pkl").open("wb") as handle:
			pickle.dump(self.model, handle)
		metadata = {
			"feature_columns": self.feature_columns,
			"label_mapping": {"0": -1, "1": 0, "2": 1},
			"scaling": "StandardScaler fit on train split only",
		}
		(output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

	@classmethod
	def load(cls, output_dir: Path) -> "LogisticRegressionBaseline":
		metadata = json.loads((output_dir / "metadata.json").read_text())
		with (output_dir / "scaler.pkl").open("rb") as handle:
			scaler = pickle.load(handle)
		with (output_dir / "model.pkl").open("rb") as handle:
			model = pickle.load(handle)
		return cls(feature_columns=list(metadata["feature_columns"]), scaler=scaler, model=model)
