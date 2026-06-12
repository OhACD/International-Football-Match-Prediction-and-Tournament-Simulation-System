import sys
from pathlib import Path

# Ensure `src` is importable when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLEAN_CSV_PATH, CLEAN_PARQUET_PATH, PROCESSED_DIR, RAW_DATASET_PATH
from src.data.clean_data import clean_matches
from src.data.load_data import load_raw_matches
from src.data.validate_data import validate_matches


def main() -> None:
    print(f"Loading raw dataset: {RAW_DATASET_PATH}")
    raw_df = load_raw_matches(RAW_DATASET_PATH)

    errors = validate_matches(raw_df)
    if errors:
        print("Validation findings:")
        for err in errors:
            print(f"- {err}")

    cleaned_df = clean_matches(raw_df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_parquet(CLEAN_PARQUET_PATH, index=False)
    cleaned_df.to_csv(CLEAN_CSV_PATH, index=False)

    print(f"Saved cleaned parquet: {CLEAN_PARQUET_PATH}")
    print(f"Saved cleaned csv: {CLEAN_CSV_PATH}")
    print(f"Rows in cleaned dataset: {len(cleaned_df)}")


if __name__ == "__main__":
    main()
