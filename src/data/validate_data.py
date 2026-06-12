import pandas as pd

from src.config import REQUIRED_RAW_COLUMNS


def _normalize_bool_like(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return None
    value_str = str(value).strip().lower()
    if value_str in {"true", "t", "1", "yes"}:
        return True
    if value_str in {"false", "f", "0", "no"}:
        return False
    return None


def validate_matches(df: pd.DataFrame) -> list[str]:
    """Return a list of validation errors from the raw dataset."""
    errors: list[str] = []

    missing_columns = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")
        return errors

    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    if parsed_dates.isna().any():
        bad_rows = int(parsed_dates.isna().sum())
        errors.append(f"Date parsing failed for {bad_rows} rows")

    for score_col in ["home_score", "away_score"]:
        numeric_scores = pd.to_numeric(df[score_col], errors="coerce")
        if numeric_scores.isna().any():
            errors.append(f"Non-numeric values detected in {score_col}")
        elif (numeric_scores < 0).any():
            errors.append(f"Negative values detected in {score_col}")

    for team_col in ["home_team", "away_team"]:
        team_series = df[team_col].astype(str).str.strip()
        if (team_series == "").any():
            errors.append(f"Empty team names detected in {team_col}")

    normalized_neutral = df["neutral"].map(_normalize_bool_like)
    if normalized_neutral.isna().any():
        errors.append("neutral column contains non-boolean values")

    duplicates = df.duplicated(subset=["date", "home_team", "away_team", "home_score", "away_score"])
    if duplicates.any():
        duplicate_count = int(duplicates.sum())
        errors.append(f"Potential duplicate matches detected: {duplicate_count}")

    missing_tournament = df["tournament"].astype(str).str.strip().eq("").sum()
    if missing_tournament > 0:
        errors.append(f"Missing tournament values detected: {int(missing_tournament)}")

    return errors
