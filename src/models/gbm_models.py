"""Gradient-boosted tree classifiers for Milestone 5.

All three wrappers share the same interface as LogisticRegressionBaseline:
  fit(X, y)           — X: pd.DataFrame with feature_columns, y: encoded [0,1,2]
  predict_proba(X)    — returns (n, 3) in MODEL_LABEL_ORDER
  predict(X)          — returns project-space labels [-1, 0, 1]
  save(output_dir)    — serialises model + metadata
  load(output_dir)    — classmethod, deserialises
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier as _CatBoost

from src.config import MODEL_LABEL_ORDER, MODEL_TO_LABEL


def _reorder_probabilities(raw: np.ndarray, classes: list[int]) -> np.ndarray:
    """Align probability columns to MODEL_LABEL_ORDER = (0, 1, 2).

    Tree classifiers sort classes by the unique labels seen during training.
    This helper ensures the output is always column-ordered as [loss, draw, win].
    """
    if list(classes) == list(MODEL_LABEL_ORDER):
        return raw
    full = np.zeros((raw.shape[0], len(MODEL_LABEL_ORDER)), dtype=float)
    for source_idx, class_label in enumerate(classes):
        full[:, class_label] = raw[:, source_idx]
    return full


def _project_predict(probabilities: np.ndarray) -> np.ndarray:
    """Argmax → model label → project label (-1, 0, 1)."""
    indices = np.argmax(probabilities, axis=1)
    model_labels = np.asarray(list(MODEL_LABEL_ORDER), dtype=int)[indices]
    return np.asarray([MODEL_TO_LABEL[int(l)] for l in model_labels], dtype=int)


# ── LightGBM ──────────────────────────────────────────────────────────────────

@dataclass
class LightGBMClassifier:
    """LightGBM multiclass classifier with project label interface."""

    feature_columns: list[str]
    n_estimators: int = 400
    num_leaves: int = 63
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_samples: int = 20
    model_: object = field(default=None, repr=False)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LightGBMClassifier":
        self.model_ = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            num_leaves=self.num_leaves,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_samples=self.min_child_samples,
            objective="multiclass",
            num_class=3,
            random_state=42,
            verbose=-1,
        )
        # Keep DataFrame feature names at fit/predict time to avoid sklearn
        # feature-name validation warnings in LightGBM's sklearn wrapper.
        self.model_.fit(X[self.feature_columns], np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model_.predict_proba(X[self.feature_columns])
        return _reorder_probabilities(raw, [int(c) for c in self.model_.classes_])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _project_predict(self.predict_proba(X))

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "model.pkl").open("wb") as fh:
            pickle.dump(self.model_, fh)
        (output_dir / "metadata.json").write_text(
            json.dumps({"feature_columns": self.feature_columns, "model_type": "lightgbm"})
        )

    @classmethod
    def load(cls, output_dir: Path) -> "LightGBMClassifier":
        meta = json.loads((output_dir / "metadata.json").read_text())
        with (output_dir / "model.pkl").open("rb") as fh:
            model = pickle.load(fh)
        instance = cls(feature_columns=list(meta["feature_columns"]))
        instance.model_ = model
        return instance


# ── XGBoost ───────────────────────────────────────────────────────────────────

@dataclass
class XGBoostClassifier:
    """XGBoost multiclass classifier with project label interface."""

    feature_columns: list[str]
    n_estimators: int = 400
    max_depth: int = 6
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    model_: object = field(default=None, repr=False)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "XGBoostClassifier":
        self.model_ = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=42,
            verbosity=0,
        )
        self.model_.fit(X[self.feature_columns].to_numpy(dtype=float), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model_.predict_proba(X[self.feature_columns].to_numpy(dtype=float))
        return _reorder_probabilities(raw, [int(c) for c in self.model_.classes_])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _project_predict(self.predict_proba(X))

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "model.pkl").open("wb") as fh:
            pickle.dump(self.model_, fh)
        (output_dir / "metadata.json").write_text(
            json.dumps({"feature_columns": self.feature_columns, "model_type": "xgboost"})
        )

    @classmethod
    def load(cls, output_dir: Path) -> "XGBoostClassifier":
        meta = json.loads((output_dir / "metadata.json").read_text())
        with (output_dir / "model.pkl").open("rb") as fh:
            model = pickle.load(fh)
        instance = cls(feature_columns=list(meta["feature_columns"]))
        instance.model_ = model
        return instance


# ── CatBoost ──────────────────────────────────────────────────────────────────

@dataclass
class CatBoostClassifier:
    """CatBoost multiclass classifier with project label interface."""

    feature_columns: list[str]
    iterations: int = 400
    depth: int = 6
    learning_rate: float = 0.05
    l2_leaf_reg: float = 3.0
    model_: object = field(default=None, repr=False)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "CatBoostClassifier":
        self.model_ = _CatBoost(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg,
            loss_function="MultiClass",
            random_seed=42,
            verbose=0,
        )
        self.model_.fit(X[self.feature_columns].to_numpy(dtype=float), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model_.predict_proba(X[self.feature_columns].to_numpy(dtype=float))
        classes = [int(c) for c in self.model_.classes_]
        return _reorder_probabilities(raw, classes)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _project_predict(self.predict_proba(X))

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "model.pkl").open("wb") as fh:
            pickle.dump(self.model_, fh)
        (output_dir / "metadata.json").write_text(
            json.dumps({"feature_columns": self.feature_columns, "model_type": "catboost"})
        )

    @classmethod
    def load(cls, output_dir: Path) -> "CatBoostClassifier":
        meta = json.loads((output_dir / "metadata.json").read_text())
        with (output_dir / "model.pkl").open("rb") as fh:
            model = pickle.load(fh)
        instance = cls(feature_columns=list(meta["feature_columns"]))
        instance.model_ = model
        return instance
