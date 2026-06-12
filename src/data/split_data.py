"""Chronological splitting and label remapping utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (
    LABEL_TO_MODEL,
    MODEL_TO_LABEL,
    NON_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TRAIN_END_YEAR,
    VALIDATION_END_YEAR,
)


@dataclass(frozen=True)
class ChronologicalSplit:
    """Container for train, validation, and test partitions."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def chronological_split(
    df: pd.DataFrame,
    train_end_year: int = TRAIN_END_YEAR,
    validation_end_year: int = VALIDATION_END_YEAR,
) -> ChronologicalSplit:
    """Split matches into chronological train, validation, and test sets."""
    years = pd.to_datetime(df["date"]).dt.year
    train = df.loc[years < train_end_year].copy()
    validation = df.loc[(years >= train_end_year) & (years <= validation_end_year)].copy()
    test = df.loc[years > validation_end_year].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("Chronological split produced an empty partition.")

    return ChronologicalSplit(train=train, validation=validation, test=test)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return model feature columns from the feature table schema."""
    return [column for column in df.columns if column not in NON_FEATURE_COLUMNS]


def encode_project_labels(labels: pd.Series | np.ndarray) -> np.ndarray:
    """Map project label space [-1, 0, 1] to model label space [0, 1, 2]."""
    encoded = pd.Series(labels).map(LABEL_TO_MODEL)
    if encoded.isnull().any():
        raise ValueError("Found labels outside the supported project label space.")
    return encoded.to_numpy(dtype=int)


def decode_model_labels(labels: pd.Series | np.ndarray) -> np.ndarray:
    """Map model label space [0, 1, 2] back to project label space [-1, 0, 1]."""
    decoded = pd.Series(labels).map(MODEL_TO_LABEL)
    if decoded.isnull().any():
        raise ValueError("Found labels outside the supported model label space.")
    return decoded.to_numpy(dtype=int)


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model inputs from the project-space target column."""
    return df.drop(columns=[TARGET_COLUMN]), df[TARGET_COLUMN].astype(int)