"""Artifact persistence helpers for Milestone 3 outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import LABEL_ORDER
from src.models.baseline import probabilities_to_labels


def save_comparison_table(metrics: list[dict], output_path: Path) -> pd.DataFrame:
	"""Persist the summary metric table used by the milestone docs."""
	table = pd.DataFrame(metrics)
	display_columns = ["model", "accuracy", "macro_f1", "log_loss", "draw_recall"]
	output_path.parent.mkdir(parents=True, exist_ok=True)
	table.loc[:, display_columns].to_csv(output_path, index=False)
	return table.loc[:, display_columns]


def save_predictions(
	model_name: str,
	identifiers: pd.DataFrame,
	y_true: pd.Series | np.ndarray,
	probabilities: np.ndarray,
	output_dir: Path,
) -> Path:
	"""Save per-match prediction outputs in project label space."""
	output_dir.mkdir(parents=True, exist_ok=True)
	predictions = identifiers.copy()
	predictions["y_true"] = np.asarray(y_true, dtype=int)
	predictions["y_pred"] = probabilities_to_labels(probabilities, label_order=LABEL_ORDER)
	predictions["prob_team_a_loss"] = probabilities[:, 0]
	predictions["prob_draw"] = probabilities[:, 1]
	predictions["prob_team_a_win"] = probabilities[:, 2]

	output_path = output_dir / f"{model_name}.csv"
	predictions.to_csv(output_path, index=False)
	return output_path


def save_metadata(metadata: dict, output_path: Path) -> None:
	"""Save run metadata for reproducibility and future inference."""
	output_path.parent.mkdir(parents=True, exist_ok=True)
	output_path.write_text(json.dumps(metadata, indent=2, default=str))
