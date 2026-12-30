"""Comprehensive tests for 8-bus validation table and application edge cases."""

import io
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app.streamlit_app as streamlit_app_module
import src.config as config
from src.calendar_exporter import (
    CALENDAR_COLUMNS,
    build_maintenance_calendar_df,
    calendar_df_to_csv_bytes,
    generate_ics_content,
)
from src.predict import (
    CSVValidationError,
    load_model,
    predict_maintenance,
    validate_fleet_csv,
)
from src.validation_suite import run_eight_bus_validation

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


class _FakeUploadedFile(io.BytesIO):
    """Minimal in-memory uploaded file object mimicking st.file_uploader output."""

    def __init__(self, raw_bytes: bytes, name: str = "upload.csv") -> None:
        super().__init__(raw_bytes)
        self.name = name


def test_eight_bus_validation_runner(tmp_path) -> None:
    """8-bus validation produces honest Pass/Fail table and saves CSV."""
    out_csv = tmp_path / "test_results.csv"
    results_df, summary = run_eight_bus_validation(output_csv_path=out_csv)

    assert out_csv.exists()
    assert len(results_df) == 8
    assert summary["total_cases"] == 8
    assert {"bus_id", "expected_output", "predicted_output", "pass_fail"}.issubset(
        set(results_df.columns)
    )
    assert set(results_df["pass_fail"]).issubset({"Pass", "Fail"})

    # At least one maintenance-required bus must be correctly identified
    correctly_caught = results_df[
        (results_df["expected_output"] == "Service Required")
        & (results_df["predicted_output"] == "Service Required")
        & (results_df["pass_fail"] == "Pass")
    ]
    assert len(correctly_caught) >= 1


def test_invalid_csv_upload_and_missing_columns_and_empty_dataset() -> None:
    """Invalid UTF-8 bytes, missing columns, and empty CSVs are handled cleanly."""
    # 1. Invalid UTF-8 / binary upload in Streamlit loader
    bad_bytes = _FakeUploadedFile(b"\xff\xfe\x00\x00not_csv", name="corrupt.csv")
    df_bad, _, _ = streamlit_app_module._load_and_validate_input(bad_bytes)
    assert df_bad is None

    # 2. Empty CSV upload
    empty_upload = _FakeUploadedFile(b"", name="empty.csv")
    df_empty, _, _ = streamlit_app_module._load_and_validate_input(empty_upload)
    assert df_empty is None

    # Direct validation check on empty DataFrame
    with pytest.raises(CSVValidationError, match="empty"):
        validate_fleet_csv(pd.DataFrame())

    # 3. Missing required columns in uploaded CSV
    missing_col_upload = _FakeUploadedFile(
        b"bus_id,kilometres_since_service\nBUS-1,4000\n",
        name="missing_cols.csv",
    )
    df_missing, _, _ = streamlit_app_module._load_and_validate_input(missing_col_upload)
    assert df_missing is None


def test_missing_values_handled_during_validation_and_prediction() -> None:
    """Missing feature values are imputed and missing bus_id rows are dropped."""
    df_with_nans = pd.DataFrame(
        {
            "bus_id": ["BUS-01", "BUS-02", None],
            "kilometres_since_service": [8500.0, np.nan, 3000.0],
            "breakdowns_last_3_months": [2, 0, 0],
            "vehicle_age_years": [9, 3, 2],
            "tyre_wear_percentage": [np.nan, 25.0, 15.0],
        }
    )

    cleaned, warnings = validate_fleet_csv(df_with_nans)
    assert len(cleaned) == 2
    assert cleaned.isna().sum().sum() == 0
    assert len(warnings) == 2

    model = load_model(config.MLP_MODEL_PATH)
    preds = predict_maintenance(model, cleaned)
    assert len(preds) == 2


def test_model_file_not_found_raises_and_app_handles_error(tmp_path, monkeypatch) -> None:
    """Missing model file raises FileNotFoundError and shows clean error in Streamlit."""
    missing_model = tmp_path / "nonexistent_mlp.joblib"
    with pytest.raises(FileNotFoundError, match="Trained model file not found"):
        load_model(missing_model)

    st.cache_resource.clear()
    monkeypatch.setattr(config, "MLP_MODEL_PATH", missing_model)
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.error) >= 1
    assert "Trained model file not found" in at.error[0].value
    st.cache_resource.clear()


def test_no_buses_requiring_maintenance_and_calendar_download(tmp_path, monkeypatch) -> None:
    """Calendar export handles 0 service-needed buses cleanly and supports downloads."""
    # Direct calendar module check with 0 service-needed buses
    all_healthy = pd.DataFrame(
        [
            {
                "bus_id": "BUS-01",
                "kilometres_since_service": 900,
                "breakdowns_last_3_months": 0,
                "predicted_service_needed": 0,
                "predicted_service_status": "No Service Required",
                "maintenance_probability_pct": 10.5,
            }
        ]
    )
    cal_df = build_maintenance_calendar_df(all_healthy)
    assert cal_df.empty
    assert list(cal_df.columns) == CALENDAR_COLUMNS

    csv_bytes = calendar_df_to_csv_bytes(cal_df)
    assert b"bus_id,predicted_service_status" in csv_bytes
    ics_text = generate_ics_content(cal_df)
    assert "BEGIN:VCALENDAR" in ics_text
    assert "BEGIN:VEVENT" not in ics_text

    # Streamlit AppTest check when dataset has only healthy buses
    healthy_csv = tmp_path / "healthy_fleet.csv"
    pd.DataFrame(
        [
            {
                "bus_id": "BUS-H1",
                "week": 1,
                "kilometres_since_service": 700,
                "breakdowns_last_3_months": 0,
                "vehicle_age_years": 1,
                "tyre_wear_percentage": 10.0,
            },
            {
                "bus_id": "BUS-H2",
                "week": 1,
                "kilometres_since_service": 950,
                "breakdowns_last_3_months": 0,
                "vehicle_age_years": 2,
                "tyre_wear_percentage": 14.0,
            },
        ]
    ).to_csv(healthy_csv, index=False)

    st.cache_data.clear()
    st.cache_resource.clear()
    monkeypatch.setattr(config, "BUS_FLEET_DATA_PATH", healthy_csv)
    monkeypatch.setattr(config, "MAINTENANCE_CALENDAR_CSV_PATH", tmp_path / "cal.csv")

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Calendar Export").run()

    assert not at.exception
    assert any("No buses are currently predicted to require service" in s.value for s in at.success)
    st.cache_data.clear()
    st.cache_resource.clear()
