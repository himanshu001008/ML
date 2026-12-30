"""Unit tests for the synthetic bus fleet dataset generator."""

import numpy as np
import pandas as pd

from src.config import DATASET_COLUMNS, TARGET_COLUMN
from src.data_generator import generate_bus_fleet_dataset, handle_missing_values, save_dataset


def test_generate_bus_fleet_dataset_shape_and_columns() -> None:
    """Dataset should contain 600 rows and all 7 required columns."""
    df = generate_bus_fleet_dataset()
    assert df.shape == (600, 7)
    assert list(df.columns) == DATASET_COLUMNS


def test_generate_bus_fleet_dataset_reproducibility() -> None:
    """Same random seed must produce identical datasets."""
    df1 = generate_bus_fleet_dataset(seed=42)
    df2 = generate_bus_fleet_dataset(seed=42)
    pd.testing.assert_frame_equal(df1, df2)


def test_generate_bus_fleet_dataset_valid_ranges_and_target() -> None:
    """Values must be realistic, clean, and target must be binary."""
    df = generate_bus_fleet_dataset()
    assert df.isna().sum().sum() == 0
    assert set(df[TARGET_COLUMN].unique()).issubset({0, 1})
    assert (df["kilometres_since_service"] >= 0).all()
    assert (df["breakdowns_last_3_months"] >= 0).all()
    assert (df["vehicle_age_years"] >= 1).all()
    assert ((df["tyre_wear_percentage"] >= 0.0) & (df["tyre_wear_percentage"] <= 100.0)).all()


def test_handle_missing_values_cleans_nan_entries() -> None:
    """Missing feature values are imputed and rows missing target/id are dropped."""
    df = generate_bus_fleet_dataset(num_buses=5, num_weeks=4)
    df.loc[0, "kilometres_since_service"] = np.nan
    df.loc[1, "tyre_wear_percentage"] = np.nan
    df.loc[2, "service_needed"] = np.nan

    cleaned = handle_missing_values(df)
    assert len(cleaned) == len(df) - 1
    assert cleaned.isna().sum().sum() == 0


def test_save_dataset_writes_csv(tmp_path) -> None:
    """save_dataset should write a readable CSV file."""
    df = generate_bus_fleet_dataset(num_buses=3, num_weeks=5)
    out_file = save_dataset(df, tmp_path / "bus_fleet.csv")
    assert out_file.exists()
    loaded = pd.read_csv(out_file)
    assert loaded.shape == (15, 7)
