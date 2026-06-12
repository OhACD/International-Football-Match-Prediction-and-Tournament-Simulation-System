import sys
from pathlib import Path

# Ensure `src` is importable when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_CSV_PATH, FEATURE_PARQUET_PATH
from src.features.build_features import build_feature_table, save_feature_table


def main() -> None:
    print("Building feature table...")
    features = build_feature_table()
    save_feature_table(features)

    print(f"Saved features parquet : {FEATURE_PARQUET_PATH}")
    print(f"Saved features csv     : {FEATURE_CSV_PATH}")
    print(f"Rows                   : {len(features)}")
    print(f"Columns                : {list(features.columns)}")

    # Spot-check: first row should have Elo=1500 for both teams.
    first = features.iloc[0]
    print(
        f"\nFirst match  : {first['team_a']} vs {first['team_b']}  ({first['date'].date()})"
    )
    print(f"  team_a_elo : {first['team_a_elo']:.1f}  (expect 1500.0)")
    print(f"  team_b_elo : {first['team_b_elo']:.1f}  (expect 1500.0)")
    print(f"  form zeros : {first['team_a_points_last_5']} / {first['team_b_points_last_5']}")

    # Sanity: label domain.
    label_counts = features["team_a_result"].value_counts().sort_index()
    print(f"\nLabel distribution (team_a_result):\n{label_counts.to_string()}")


if __name__ == "__main__":
    main()
