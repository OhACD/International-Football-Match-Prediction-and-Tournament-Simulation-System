import pandas as pd

from src.config import LABEL_ENCODING


def _normalize_neutral(value: object) -> bool:
    if isinstance(value, bool):
        return value
    value_str = str(value).strip().lower()
    if value_str in {"true", "t", "1", "yes"}:
        return True
    if value_str in {"false", "f", "0", "no"}:
        return False
    return False


def _to_result_label(team_a_score: int, team_b_score: int) -> int:
    if team_a_score > team_b_score:
        return LABEL_ENCODING["team_a_win"]
    if team_a_score < team_b_score:
        return LABEL_ENCODING["team_a_loss"]
    return LABEL_ENCODING["draw"]


def clean_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and enrich raw matches for downstream modeling."""
    cleaned = df.copy()

    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned["home_team"] = cleaned["home_team"].astype(str).str.strip()
    cleaned["away_team"] = cleaned["away_team"].astype(str).str.strip()

    cleaned["home_score"] = pd.to_numeric(cleaned["home_score"], errors="coerce")
    cleaned["away_score"] = pd.to_numeric(cleaned["away_score"], errors="coerce")

    cleaned["neutral"] = cleaned["neutral"].map(_normalize_neutral)
    cleaned["tournament"] = cleaned["tournament"].fillna("Unknown").astype(str).str.strip()
    cleaned.loc[cleaned["tournament"] == "", "tournament"] = "Unknown"

    # Keep only rows that can support deterministic labeling and temporal ordering.
    valid_mask = (
        cleaned["date"].notna()
        & cleaned["home_score"].notna()
        & cleaned["away_score"].notna()
        & (cleaned["home_score"] >= 0)
        & (cleaned["away_score"] >= 0)
        & cleaned["home_team"].ne("")
        & cleaned["away_team"].ne("")
    )
    cleaned = cleaned.loc[valid_mask].copy()

    cleaned["home_score"] = cleaned["home_score"].astype(int)
    cleaned["away_score"] = cleaned["away_score"].astype(int)

    # Phase 1 mapping: Team A is home team.
    cleaned["team_a"] = cleaned["home_team"]
    cleaned["team_b"] = cleaned["away_team"]
    cleaned["team_a_score"] = cleaned["home_score"]
    cleaned["team_b_score"] = cleaned["away_score"]

    cleaned["goal_difference"] = cleaned["team_a_score"] - cleaned["team_b_score"]
    cleaned["is_draw"] = cleaned["goal_difference"] == 0
    cleaned["is_team_a_win"] = cleaned["goal_difference"] > 0
    cleaned["is_team_a_loss"] = cleaned["goal_difference"] < 0
    cleaned["team_a_result"] = cleaned.apply(
        lambda row: _to_result_label(row["team_a_score"], row["team_b_score"]),
        axis=1,
    )

    cleaned = cleaned.sort_values("date").reset_index(drop=True)
    return cleaned
