from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATASET_PATH = PROJECT_ROOT / "dataset" / "archive" / "results.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CLEAN_PARQUET_PATH = PROCESSED_DIR / "matches_clean.parquet"
CLEAN_CSV_PATH = PROCESSED_DIR / "matches_clean.csv"
BASELINE_DIR = PROCESSED_DIR / "baselines"
BASELINE_METRICS_PATH = BASELINE_DIR / "baseline_metrics.csv"
BASELINE_METADATA_PATH = BASELINE_DIR / "baseline_metadata.json"
BASELINE_PREDICTIONS_DIR = BASELINE_DIR / "predictions"
LOGISTIC_ARTIFACT_DIR = BASELINE_DIR / "logistic_regression"

REQUIRED_RAW_COLUMNS = [
    "date",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "tournament",
    "city",
    "country",
    "neutral",
]

# Label encoding: Team A loss=-1, draw=0, Team A win=1.
LABEL_ENCODING = {
    "team_a_loss": -1,
    "draw": 0,
    "team_a_win": 1,
}
LABEL_ORDER: tuple[int, int, int] = (-1, 0, 1)
MODEL_LABEL_ORDER: tuple[int, int, int] = (0, 1, 2)
LABEL_TO_MODEL = {-1: 0, 0: 1, 1: 2}
MODEL_TO_LABEL = {0: -1, 1: 0, 2: 1}
TARGET_COLUMN = "team_a_result"
IDENTIFIER_COLUMNS: tuple[str, str, str] = ("date", "team_a", "team_b")
NON_FEATURE_COLUMNS: tuple[str, str, str, str] = (
    "date",
    "team_a",
    "team_b",
    TARGET_COLUMN,
)

# Feature engineering
ELO_INITIAL: int = 1500
ELO_K: int = 30
FORM_WINDOW: int = 5

FEATURE_PARQUET_PATH = PROCESSED_DIR / "features.parquet"
FEATURE_CSV_PATH = PROCESSED_DIR / "features.csv"

# ── Baseline Modeling (Milestone 3) ───────────────────────────────────────────
BASELINE_DIR = PROCESSED_DIR / "baselines"
BASELINE_METRICS_PATH = BASELINE_DIR / "baseline_metrics.csv"
BASELINE_LOGISTIC_MODEL_PATH = BASELINE_DIR / "logistic_pipeline.joblib"
BASELINE_METADATA_PATH = BASELINE_DIR / "baseline_metadata.json"

DATE_SPLIT_TRAIN_END = "2013-12-31"
DATE_SPLIT_VAL_END = "2018-12-31"
TRAIN_END_YEAR: int = 2014
VALIDATION_END_YEAR: int = 2018

# PyTorch Modeling (Milestone 4)
PYTORCH_DIR = PROCESSED_DIR / "pytorch"
PYTORCH_METRICS_PATH = PYTORCH_DIR / "pytorch_metrics.csv"
PYTORCH_COMPARISON_PATH = PYTORCH_DIR / "pytorch_vs_baselines.csv"
PYTORCH_METADATA_PATH = PYTORCH_DIR / "pytorch_metadata.json"
PYTORCH_PREDICTIONS_DIR = PYTORCH_DIR / "predictions"
PYTORCH_CHECKPOINT_PATH = PYTORCH_DIR / "best_model.pt"
PYTORCH_SCALER_PATH = PYTORCH_DIR / "scaler.pkl"
PYTORCH_TRIALS_PATH = PYTORCH_DIR / "trial_results.csv"

PYTORCH_RANDOM_SEED: int = 42
PYTORCH_DEFAULT_BATCH_SIZE: int = 64
PYTORCH_DEFAULT_EPOCHS: int = 60
PYTORCH_DEFAULT_LEARNING_RATE: float = 1e-3
PYTORCH_DEFAULT_WEIGHT_DECAY: float = 1e-4
PYTORCH_DROPOUT: float = 0.30

# ── Milestone 5 – Accuracy Uplift ─────────────────────────────────────────────
FORM_WINDOW_LONG: int = 10          # rolling window for enriched form/goal features
FEATURE_V2_PARQUET_PATH = PROCESSED_DIR / "features_v2.parquet"
FEATURE_V2_CSV_PATH = PROCESSED_DIR / "features_v2.csv"

M5_DIR = PROCESSED_DIR / "milestone5"
M5_LEADERBOARD_PATH = M5_DIR / "leaderboard.csv"
M5_PREDICTIONS_DIR = M5_DIR / "predictions"
M5_METADATA_PATH = M5_DIR / "metadata.json"
M5_ARTIFACTS_DIR = M5_DIR / "artifacts"
M5_ROLLING_BACKTEST_PATH = M5_DIR / "rolling_window_backtest.csv"
M5_CALIBRATION_SWEEP_PATH = M5_DIR / "calibration_sweep.csv"
M5_DRAW_THRESHOLD_PATH = M5_DIR / "draw_threshold_sweep.csv"
M5_RANDOM_SEED: int = 42

# Keywords used to classify tournament tier from the `tournament` column.
WORLD_CUP_KEYWORDS: tuple[str, ...] = ("FIFA World Cup",)
FRIENDLY_KEYWORDS: tuple[str, ...] = ("Friendly",)
QUALIFIER_KEYWORDS: tuple[str, ...] = ("qualification", "qualifier", "Qualifying")
CONTINENTAL_KEYWORDS: tuple[str, ...] = (
    "UEFA",
    "CONMEBOL",
    "CONCACAF",
    "CAF",
    "AFC",
    "OFC",
    "Copa America",
    "African Cup",
    "Gold Cup",
    "Nations Cup",
    "European Championship",
)
