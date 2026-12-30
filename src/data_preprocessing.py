"""Data loading, quality checks, cleaning, and feature/target preparation.

Responsibilities:
- Load raw bus fleet CSV data with Pandas.
- Inspect missing values and duplicate records.
- Clean missing values and remove duplicates.
- Separate input features (`X`) from identifiers (`bus_id`, `week`) and the
  target (`service_needed`) so there is zero target leakage.
- Standardize numeric features (z-score scaling) and save processed data.
"""

from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd

from src.config import (
    FEATURE_COLUMNS,
    ID_COLUMNS,
    PROCESSED_DATA_DIR,
    TARGET_COLUMN,
)
from src.data_generator import handle_missing_values


def load_raw_data(file_path: Path) -> pd.DataFrame:
    """Load the raw fleet CSV without modifying it yet (for EDA checks)."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    return pd.read_csv(file_path)


def check_data_quality(df: pd.DataFrame) -> Dict[str, object]:
    """Return missing-value counts and duplicate-row counts for inspection."""
    missing_by_col = df.isna().sum()
    exact_duplicates = int(df.duplicated().sum())

    key_duplicates = 0
    if all(col in df.columns for col in ID_COLUMNS):
        key_duplicates = int(df.duplicated(subset=ID_COLUMNS).sum())

    return {
        "shape": df.shape,
        "missing_by_column": missing_by_col,
        "total_missing": int(missing_by_col.sum()),
        "exact_duplicates": exact_duplicates,
        "key_duplicates": key_duplicates,
    }


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows and duplicate `(bus_id, week)` snapshots."""
    cleaned = df.drop_duplicates().copy()
    if all(col in cleaned.columns for col in ID_COLUMNS):
        cleaned = cleaned.drop_duplicates(subset=ID_COLUMNS, keep="first")
    return cleaned.reset_index(drop=True)


def clean_fleet_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply full data cleaning: handle missing values and remove duplicates."""
    cleaned = handle_missing_values(df)
    cleaned = remove_duplicates(cleaned)
    return cleaned


def load_fleet_data(file_path: Path) -> pd.DataFrame:
    """Load fleet dataset from CSV and apply standard cleaning."""
    raw_df = load_raw_data(file_path)
    return clean_fleet_data(raw_df)


def split_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return input feature matrix `X` and binary target vector `y`.

    Explicitly selects only `FEATURE_COLUMNS` for `X`:
    - Excludes `bus_id` and `week` (identifiers/time index; prevents memorizing
      individual bus IDs instead of learning general maintenance risk patterns).
    - Excludes `service_needed` (target variable; prevents target leakage).
    """
    missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required feature columns: {missing_features}")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def standardize_features(X: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply z-score standardization `(x - mean) / std` to numeric features.

    Standardization puts features on comparable scales (mean ~ 0, std ~ 1),
    which helps distance-based and linear models (e.g., Logistic Regression, SVM)
    converge properly despite `kilometres_since_service` (0-15,000) being much
    larger in magnitude than `breakdowns_last_3_months` (0-5).

    Returns:
        (X_scaled, scaler_stats) where `scaler_stats` stores mean and std per column.
    """
    means = X.mean(axis=0)
    stds = X.std(axis=0, ddof=0).replace(0.0, 1.0)
    X_scaled = (X - means) / stds

    scaler_stats = pd.DataFrame({"mean": means, "std": stds})
    return X_scaled, scaler_stats


def save_preprocessed_outputs(
    cleaned_df: pd.DataFrame,
    X: pd.DataFrame,
    X_scaled: pd.DataFrame,
    y: pd.Series,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> Dict[str, Path]:
    """Save cleaned dataset, feature matrices, and target vector to `data/processed/`."""
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "cleaned_csv": output_dir / "bus_fleet_cleaned.csv",
        "X_features_csv": output_dir / "X_features.csv",
        "X_scaled_csv": output_dir / "X_scaled.csv",
        "y_target_csv": output_dir / "y_target.csv",
    }

    cleaned_df.to_csv(paths["cleaned_csv"], index=False)
    X.to_csv(paths["X_features_csv"], index=False)
    X_scaled.to_csv(paths["X_scaled_csv"], index=False)
    y.to_frame(name=TARGET_COLUMN).to_csv(paths["y_target_csv"], index=False)
    return paths
