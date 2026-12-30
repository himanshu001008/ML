"""Exploratory Data Analysis (EDA) and Preprocessing script.

Walks through all 10 viva-ready steps using Pandas, NumPy, and Matplotlib:
1. Load `data/bus_fleet.csv`
2. Display first 5 and last 5 records
3. Check dataset shape
4. Check missing values
5. Check duplicate records
6. Display descriptive statistics
7. Analyse distribution of `service_needed`
8. Visualise breakdowns, vehicle age, tyre wear, and kilometres since service
9. Identify relationships between maintenance features and `service_needed`
10. Prepare and standardize `X` and `y` (excluding `bus_id`, `week`, and `service_needed`)
"""

import matplotlib.pyplot as plt
import pandas as pd

from src.config import (
    BUS_FLEET_DATA_PATH,
    CHARTS_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from src.data_preprocessing import (
    check_data_quality,
    clean_fleet_data,
    load_raw_data,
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


def run_eda_and_preprocessing() -> None:
    """Execute the full EDA and preprocessing pipeline."""
    # Step 1: Load dataset
    print("=== Step 1: Load data/bus_fleet.csv ===")
    raw_df = load_raw_data(BUS_FLEET_DATA_PATH)
    print(f"Loaded dataset from: {BUS_FLEET_DATA_PATH}")

    # Step 2: First 5 and last 5 records
    print("\n=== Step 2: First 5 Records ===")
    print(raw_df.head(5).to_string(index=False))

    print("\n=== Step 2: Last 5 Records ===")
    print(raw_df.tail(5).to_string(index=False))

    # Step 3, 4, 5: Shape, missing values, and duplicates
    quality = check_data_quality(raw_df)
    print("\n=== Step 3: Dataset Shape ===")
    print(f"Rows: {quality['shape'][0]}, Columns: {quality['shape'][1]}")

    print("\n=== Step 4: Missing Values Check ===")
    print(quality["missing_by_column"].to_string())
    print(f"Total missing values: {quality['total_missing']}")

    print("\n=== Step 5: Duplicate Records Check ===")
    print(f"Exact duplicate rows: {quality['exact_duplicates']}")
    print(f"Duplicate (bus_id, week) rows: {quality['key_duplicates']}")

    # Apply cleaning (handles missing values and removes any duplicates)
    cleaned_df = clean_fleet_data(raw_df)

    # Step 6: Descriptive statistics
    print("\n=== Step 6: Descriptive Statistics (Numerical Columns) ===")
    print(cleaned_df.describe().round(2).to_string())

    # Step 7: Distribution of target variable `service_needed`
    print("\n=== Step 7: Distribution of service_needed ===")
    counts = cleaned_df[TARGET_COLUMN].value_counts().sort_index()
    pcts = (cleaned_df[TARGET_COLUMN].value_counts(normalize=True).sort_index() * 100).round(2)
    target_summary = pd.DataFrame(
        {
            "label": ["0 (No service required)", "1 (Service required)"],
            "count": [int(counts.get(0, 0)), int(counts.get(1, 0))],
            "percentage (%)": [float(pcts.get(0, 0.0)), float(pcts.get(1, 0.0))],
        }
    )
    print(target_summary.to_string(index=False))

    # Step 8 & 9: Visualizations and feature-target relationships
    print("\n=== Steps 8 & 9: Feature Distributions & Relationships with service_needed ===")
    group_means = cleaned_df.groupby(TARGET_COLUMN)[FEATURE_COLUMNS].mean().round(2)
    print("Mean feature values grouped by service_needed:")
    print(group_means.to_string())

    correlations = (
        cleaned_df[FEATURE_COLUMNS + [TARGET_COLUMN]]
        .corr(numeric_only=True)[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(ascending=False)
        .round(4)
    )
    print("\nPearson correlation with service_needed:")
    print(correlations.to_string())

    # Save Matplotlib plots to outputs/charts/
    chart_paths = {
        "target_distribution": CHARTS_DIR / "01_service_needed_distribution.png",
        "feature_distributions": CHARTS_DIR / "02_feature_distributions.png",
        "features_vs_target": CHARTS_DIR / "03_features_vs_service_needed.png",
        "correlation_heatmap": CHARTS_DIR / "04_correlation_heatmap.png",
    }

    fig1 = plot_target_distribution(cleaned_df, save_path=chart_paths["target_distribution"])
    plt.close(fig1)

    fig2 = plot_feature_distributions(cleaned_df, save_path=chart_paths["feature_distributions"])
    plt.close(fig2)

    fig3 = plot_features_vs_target(cleaned_df, save_path=chart_paths["features_vs_target"])
    plt.close(fig3)

    fig4 = plot_correlation_heatmap(cleaned_df, save_path=chart_paths["correlation_heatmap"])
    plt.close(fig4)

    print("\nSaved EDA plots:")
    for name, path in chart_paths.items():
        print(f"- {name}: {path}")

    # Step 10: Prepare feature matrix X and target y (excluding bus_id, week, service_needed)
    print("\n=== Step 10: Prepare Feature Matrix X and Target y ===")
    X, y = split_features_and_target(cleaned_df)
    X_scaled, scaler_stats = standardize_features(X)
    saved_paths = save_preprocessed_outputs(cleaned_df, X, X_scaled, y)

    print(f"X shape: {X.shape} | Columns: {list(X.columns)}")
    print(f"y shape: {y.shape} | Target column: {y.name}")
    print("Excluded from X: ['bus_id', 'week', 'service_needed']")
    print("\nStandardization statistics (mean & std used for z-score scaling):")
    print(scaler_stats.round(3).to_string())

    print("\nSaved preprocessed datasets:")
    for key, path in saved_paths.items():
        print(f"- {key}: {path}")


if __name__ == "__main__":
    run_eda_and_preprocessing()
