"""Inference and CSV validation module for Bus Fleet Maintenance Predictor.

Responsibilities:
- Validate uploaded fleet CSV files before prediction.
- Load the saved Scikit-Learn MLP pipeline from `models/` using Joblib.
- Predict `service_needed` (0/1) and maintenance probability for each bus.
- Exclude target (`service_needed`) and identifier columns from model inputs.
"""

from pathlib import Path
from typing import List, Tuple
import joblib
import pandas as pd

from src.config import FEATURE_COLUMNS, MLP_MODEL_PATH, TARGET_COLUMN
from src.data_generator import handle_missing_values


class CSVValidationError(ValueError):
    """Raised when an uploaded fleet CSV fails schema or data validation."""


def validate_fleet_csv(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Validate and clean a fleet DataFrame for prediction.

    Checks:
    - DataFrame is non-empty.
    - Required columns (`bus_id` + all 4 `FEATURE_COLUMNS`) exist.
    - Feature columns can be parsed as numeric values.
    - Missing numeric values are safely handled.

    Returns:
        (cleaned_df, warnings_list)
    """
    if df is None or df.empty:
        raise CSVValidationError("The uploaded CSV file is empty. Please upload a CSV with bus records.")

    required_cols = ["bus_id"] + FEATURE_COLUMNS
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise CSVValidationError(
            "Missing required column(s): "
            + ", ".join(missing_cols)
            + ". Expected columns: bus_id, "
            + ", ".join(FEATURE_COLUMNS)
            + "."
        )

    cleaned = df.copy()
    warnings: List[str] = []

    # Check if any feature values fail numeric conversion
    for col in FEATURE_COLUMNS:
        converted = pd.to_numeric(cleaned[col], errors="coerce")
        invalid_count = int(converted.isna().sum() - cleaned[col].isna().sum())
        if invalid_count > 0:
            raise CSVValidationError(
                f"Column '{col}' contains {invalid_count} non-numeric value(s). "
                "Please ensure all feature columns contain valid numbers."
            )
        cleaned[col] = converted

    if cleaned["bus_id"].isna().any():
        missing_ids = int(cleaned["bus_id"].isna().sum())
        warnings.append(f"Dropped {missing_ids} row(s) with missing bus_id.")
        cleaned = cleaned.dropna(subset=["bus_id"]).reset_index(drop=True)

    # Check missing feature values before imputing
    missing_feature_count = int(cleaned[FEATURE_COLUMNS].isna().sum().sum())
    if missing_feature_count > 0:
        warnings.append(
            f"Filled {missing_feature_count} missing feature value(s) using column medians."
        )

    # Reuse centralized missing-value handling for numeric feature columns
    cleaned = handle_missing_values(cleaned)

    if cleaned.empty:
        raise CSVValidationError("No valid bus rows remain after cleaning missing values.")

    cleaned["bus_id"] = cleaned["bus_id"].astype(str)
    return cleaned, warnings


def select_latest_bus_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per bus (latest `week` if available, else last occurrence)."""
    if "week" in df.columns:
        sorted_df = df.sort_values(by=["bus_id", "week"], ascending=[True, True])
        return sorted_df.drop_duplicates(subset=["bus_id"], keep="last").reset_index(drop=True)
    return df.drop_duplicates(subset=["bus_id"], keep="last").reset_index(drop=True)


def load_model(model_path: Path = MLP_MODEL_PATH):
    """Load a trained Scikit-Learn pipeline artifact using Joblib."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{model_path}'. "
            "Run `python -m src.train_model` first."
        )
    return joblib.load(model_path)


def _classify_risk_tier(prob: float) -> str:
    """Map maintenance probability to an easy-to-read risk tier."""
    if prob >= 0.70:
        return "High"
    if prob >= 0.50:
        return "Medium"
    return "Low"


def predict_maintenance(model, input_df: pd.DataFrame) -> pd.DataFrame:
    """Generate maintenance predictions and risk probabilities for bus records.

    Explicitly excludes `service_needed`, `bus_id`, and `week` from the feature
    matrix `X` passed into the trained model pipeline.
    """
    cleaned_df, _ = validate_fleet_csv(input_df)

    # Strictly select only the 4 model input features (never pass TARGET_COLUMN)
    X = cleaned_df[FEATURE_COLUMNS].copy()
    assert TARGET_COLUMN not in X.columns

    preds = model.predict(X).astype(int)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
    else:
        probs = preds.astype(float)

    result_df = cleaned_df.copy()
    result_df["predicted_service_needed"] = preds
    result_df["predicted_service_status"] = result_df["predicted_service_needed"].map(
        {1: "Service Required", 0: "No Service Required"}
    )
    result_df["maintenance_probability_pct"] = (probs * 100.0).round(1)
    result_df["risk_level"] = [ _classify_risk_tier(float(p)) for p in probs ]

    # Sort highest-risk / service-required buses first for quick inspection
    result_df = result_df.sort_values(
        by=["predicted_service_needed", "maintenance_probability_pct"],
        ascending=[False, False],
    ).reset_index(drop=True)

    return result_df
