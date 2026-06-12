from pathlib import Path

import pandas as pd

from src.config import RAW_DATASET_PATH


def load_raw_matches(path: Path | None = None) -> pd.DataFrame:
    """Load the canonical raw match dataset."""
    dataset_path = Path(path) if path is not None else RAW_DATASET_PATH
    if not dataset_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)
    return df
