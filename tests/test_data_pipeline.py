from src.data.clean_data import clean_matches
from src.data.load_data import load_raw_matches
from src.data.validate_data import validate_matches


def test_raw_dataset_loads() -> None:
    df = load_raw_matches()
    assert not df.empty


def test_validation_returns_list() -> None:
    df = load_raw_matches()
    errors = validate_matches(df)
    assert isinstance(errors, list)


def test_clean_data_generates_label_domain() -> None:
    df = load_raw_matches()
    cleaned = clean_matches(df)
    assert "team_a_result" in cleaned.columns
    assert set(cleaned["team_a_result"].unique()).issubset({-1, 0, 1})
