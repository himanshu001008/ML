"""Unit tests for CSV validation and MLP model inference."""

import pandas as pd
import pytest

from src.config import MLP_MODEL_PATH
from src.data_generator import generate_bus_fleet_dataset
from src.predict import (
    CSVValidationError,
    load_model,
    predict_maintenance,
    select_latest_bus_snapshot,
    validate_fleet_csv,
)


def test_validate_fleet_csv_rejects_missing_columns() -> None:
    """Uploading a CSV missing required feature columns must raise CSVValidationError."""
    bad_df = pd.DataFrame({"bus_id": ["BUS-1"], "kilometres_since_service": [5000]})
    with pytest.raises(CSVValidationError, match="Missing required column"):
        validate_fleet_csv(bad_df)


def test_validate_fleet_csv_rejects_non_numeric_features() -> None:
    """Non-numeric values in numeric columns must raise CSVValidationError."""
    bad_df = pd.DataFrame(
        {
            "bus_id": ["BUS-1"],
            "kilometres_since_service": ["not_a_number"],
            "breakdowns_last_3_months": [1],
            "vehicle_age_years": [5],
            "tyre_wear_percentage": [40.0],
        }
    )
    with pytest.raises(CSVValidationError, match="non-numeric"):
        validate_fleet_csv(bad_df)


def test_predict_maintenance_with_saved_mlp_model() -> None:
    """Saved MLP model predicts cleanly on latest snapshot without using target."""
    df = generate_bus_fleet_dataset(num_buses=5, num_weeks=4, seed=42)
    snapshot = select_latest_bus_snapshot(df)
    assert len(snapshot) == 5

    # Remove ground truth target to simulate unseen uploaded fleet CSV
    unseen = snapshot.drop(columns=["service_needed"])
    model = load_model(MLP_MODEL_PATH)
    preds = predict_maintenance(model, unseen)

    assert len(preds) == 5
    assert set(preds["predicted_service_status"]).issubset(
        {"Service Required", "No Service Required"}
    )
    assert ((preds["maintenance_probability_pct"] >= 0.0) & (preds["maintenance_probability_pct"] <= 100.0)).all()
