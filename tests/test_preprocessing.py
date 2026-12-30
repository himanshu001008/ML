"""Unit tests for data quality checks, cleaning, standardization, and EDA charts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, TARGET_COLUMN
from src.data_generator import generate_bus_fleet_dataset, save_dataset
from src.data_preprocessing import (
    check_data_quality,
    clean_fleet_data,
    load_fleet_data,
    load_raw_data,
    remove_duplicates,
    save_preprocessed_outputs,
    split_features_and_target,
    standardize_features,
)
from src.visualizations import (
    plot_correlation_heatmap,
    plot_feature_distributions,
    plot_features_vs_target,
    plot_target_distribution,
)


def test_load_fleet_data_and_split_excludes_target(tmp_path) -> None:
    """Feature matrix X must exclude service_needed and identifier columns."""
    df = generate_bus_fleet_dataset(num_buses=4, num_weeks=5)
    csv_path = save_dataset(df, tmp_path / "bus_fleet.csv")

    loaded = load_fleet_data(csv_path)
    X, y = split_features_and_target(loaded)

    assert list(X.columns) == FEATURE_COLUMNS
    assert TARGET_COLUMN not in X.columns
    assert "bus_id" not in X.columns
    assert "week" not in X.columns
    assert y.name == TARGET_COLUMN
    assert len(X) == len(y) == 20


def test_check_data_quality_and_remove_duplicates(tmp_path) -> None:
    """Quality check detects duplicates and missing values; cleaning removes them."""
    df = generate_bus_fleet_dataset(num_buses=3, num_weeks=4)
    # Append an exact duplicate row and inject a missing value
    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    dup_df.loc[1, "tyre_wear_percentage"] = np.nan

    csv_path = save_dataset(dup_df, tmp_path / "dup.csv")
    raw = load_raw_data(csv_path)
    quality = check_data_quality(raw)

    assert quality["total_missing"] == 1
    assert quality["exact_duplicates"] == 1
    assert quality["key_duplicates"] == 1

    cleaned = clean_fleet_data(raw)
    assert len(cleaned) == len(df)
    assert cleaned.isna().sum().sum() == 0
    assert remove_duplicates(cleaned).shape == cleaned.shape


def test_standardize_features_and_save_outputs(tmp_path) -> None:
    """Standardized features have ~0 mean and ~1 std and save cleanly."""
    df = generate_bus_fleet_dataset(num_buses=6, num_weeks=5)
    X, y = split_features_and_target(df)
    X_scaled, stats = standardize_features(X)

    assert np.allclose(X_scaled.mean(axis=0).values, 0.0, atol=1e-9)
    assert np.allclose(X_scaled.std(axis=0, ddof=0).values, 1.0, atol=1e-9)
    assert list(stats.columns) == ["mean", "std"]

    saved = save_preprocessed_outputs(df, X, X_scaled, y, output_dir=tmp_path)
    for path in saved.values():
        assert path.exists()


def test_eda_plots_save_to_disk(tmp_path) -> None:
    """All 4 EDA Matplotlib charts should render and save without error."""
    df = generate_bus_fleet_dataset(num_buses=8, num_weeks=6)
    paths = [
        tmp_path / "target.png",
        tmp_path / "features.png",
        tmp_path / "vs_target.png",
        tmp_path / "corr.png",
    ]

    figs = [
        plot_target_distribution(df, save_path=paths[0]),
        plot_feature_distributions(df, save_path=paths[1]),
        plot_features_vs_target(df, save_path=paths[2]),
        plot_correlation_heatmap(df, save_path=paths[3]),
    ]

    for fig, path in zip(figs, paths):
        plt.close(fig)
        assert path.exists()
        assert path.stat().st_size > 0
