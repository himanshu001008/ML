"""Centralized configuration, paths, and project constants."""

from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories and dataset path
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
BUS_FLEET_DATA_PATH = DATA_DIR / "bus_fleet.csv"

# Dataset schema constants
ID_COLUMNS = ["bus_id", "week"]
FEATURE_COLUMNS = [
    "kilometres_since_service",
    "breakdowns_last_3_months",
    "vehicle_age_years",
    "tyre_wear_percentage",
]
TARGET_COLUMN = "service_needed"
DATASET_COLUMNS = ID_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]

# Model artifacts directory and saved pipelines
MODELS_DIR = BASE_DIR / "models"
MLP_MODEL_PATH = MODELS_DIR / "mlp_pipeline.joblib"
LOGREG_MODEL_PATH = MODELS_DIR / "logistic_regression_pipeline.joblib"

# Output directories
OUTPUTS_DIR = BASE_DIR / "outputs"
CALENDARS_DIR = OUTPUTS_DIR / "calendars"
CHARTS_DIR = OUTPUTS_DIR / "charts"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"
MAINTENANCE_CALENDAR_CSV_PATH = OUTPUTS_DIR / "maintenance_calendar.csv"
TEST_RESULTS_CSV_PATH = OUTPUTS_DIR / "test_results.csv"

# Default random seed for reproducibility
RANDOM_STATE = 42
