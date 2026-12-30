"""Synthetic dataset generator for the Bus Fleet Maintenance Predictor.

Generates approximately 600 realistic bus-week records with reproducible
randomness, realistic maintenance-risk patterns, and controlled noise.
Saves the resulting dataset to `data/bus_fleet.csv`.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    BUS_FLEET_DATA_PATH,
    DATASET_COLUMNS,
    FEATURE_COLUMNS,
    ID_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean any missing values in the fleet dataset.

    - Drops rows missing critical identifiers (`bus_id`, `week`) or the binary
      target (`service_needed`).
    - Fills missing numeric feature values using column medians.
    """
    cleaned = df.copy()

    critical_cols = [col for col in ID_COLUMNS + [TARGET_COLUMN] if col in cleaned.columns]
    if critical_cols:
        cleaned = cleaned.dropna(subset=critical_cols)

    for col in FEATURE_COLUMNS:
        if col in cleaned.columns and cleaned[col].isna().any():
            median_val = cleaned[col].median()
            cleaned[col] = cleaned[col].fillna(median_val)

    return cleaned.reset_index(drop=True)


def _compute_service_probability(
    kilometres_since_service: float,
    breakdowns_last_3_months: int,
    vehicle_age_years: float,
    tyre_wear_percentage: float,
    noise: float,
) -> float:
    """Compute probability of needing service using a realistic risk model.

    Higher mileage since service, recent breakdowns, older bus age, and higher
    tyre wear increase the latent log-odds of `service_needed = 1`, while added
    noise prevents deterministic separation.
    """
    logit = (
        -3.6
        + 0.00032 * max(kilometres_since_service - 3500.0, 0.0)
        + 0.95 * breakdowns_last_3_months
        + 0.11 * vehicle_age_years
        + 0.045 * max(tyre_wear_percentage - 40.0, 0.0)
        + noise
    )
    return float(1.0 / (1.0 + np.exp(-logit)))


def generate_bus_fleet_dataset(
    num_buses: int = 30,
    num_weeks: int = 20,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate a reproducible synthetic dataset of bus-week maintenance records.

    Args:
        num_buses: Number of unique buses in the fleet (default: 30).
        num_weeks: Number of consecutive weeks simulated per bus (default: 20).
        seed: Fixed random seed for reproducibility.

    Returns:
        A Pandas DataFrame with `num_buses * num_weeks` rows (600 by default)
        and columns matching `DATASET_COLUMNS`.
    """
    rng = np.random.default_rng(seed)
    records = []

    for bus_idx in range(1, num_buses + 1):
        bus_id = f"BUS-{bus_idx:03d}"
        vehicle_age = int(rng.integers(1, 15))  # 1 to 14 years old

        # Initial bus state at week 1
        km_since_service = float(rng.uniform(400.0, 8500.0))
        tyre_wear = float(rng.uniform(10.0, 68.0))
        # Older buses have slightly higher baseline breakdown rates
        recent_breakdowns = int(rng.poisson(lam=0.25 + 0.05 * vehicle_age))
        recent_breakdowns = min(recent_breakdowns, 4)

        for week in range(1, num_weeks + 1):
            # Weekly mileage driven by an active transit bus (~650 to 1,350 km)
            if week > 1:
                weekly_km = float(rng.normal(loc=980.0, scale=180.0))
                weekly_km = float(np.clip(weekly_km, 450.0, 1550.0))
                km_since_service += weekly_km

                # Tyre wear increases modestly with distance driven
                tyre_wear += (weekly_km / 1000.0) * float(rng.uniform(2.2, 3.8))
                tyre_wear = float(np.clip(tyre_wear, 5.0, 98.0))

                # Update rolling 3-month breakdown count with slight age dependency
                breakdown_prob = min(0.04 + 0.012 * vehicle_age + 0.000005 * km_since_service, 0.35)
                new_breakdown = int(rng.random() < breakdown_prob)
                # Decay older breakdowns occasionally while keeping count realistic
                if recent_breakdowns > 0 and rng.random() < 0.22:
                    recent_breakdowns -= 1
                recent_breakdowns = int(np.clip(recent_breakdowns + new_breakdown, 0, 5))

            km_rounded = int(round(km_since_service))
            tyre_rounded = round(tyre_wear, 1)

            # Gaussian noise ensures realistic borderline uncertainty
            noise = float(rng.normal(loc=0.0, scale=0.65))
            service_prob = _compute_service_probability(
                kilometres_since_service=km_rounded,
                breakdowns_last_3_months=recent_breakdowns,
                vehicle_age_years=vehicle_age,
                tyre_wear_percentage=tyre_rounded,
                noise=noise,
            )
            service_needed = int(rng.binomial(n=1, p=service_prob))

            records.append(
                {
                    "bus_id": bus_id,
                    "week": week,
                    "kilometres_since_service": km_rounded,
                    "breakdowns_last_3_months": recent_breakdowns,
                    "vehicle_age_years": vehicle_age,
                    "tyre_wear_percentage": tyre_rounded,
                    "service_needed": service_needed,
                }
            )

            # If service was needed this week, reset post-service wear for next week
            if service_needed == 1:
                km_since_service = float(rng.uniform(0.0, 250.0))
                if tyre_wear >= 65.0:
                    tyre_wear = float(rng.uniform(5.0, 14.0))

    df = pd.DataFrame(records, columns=DATASET_COLUMNS)
    df = handle_missing_values(df)

    # Enforce explicit dtypes
    df["week"] = df["week"].astype(int)
    df["kilometres_since_service"] = df["kilometres_since_service"].astype(int)
    df["breakdowns_last_3_months"] = df["breakdowns_last_3_months"].astype(int)
    df["vehicle_age_years"] = df["vehicle_age_years"].astype(int)
    df["tyre_wear_percentage"] = df["tyre_wear_percentage"].astype(float)
    df["service_needed"] = df["service_needed"].astype(int)

    return df


def save_dataset(df: pd.DataFrame, output_path: Path = BUS_FLEET_DATA_PATH) -> Path:
    """Save the generated DataFrame to CSV, creating parent directories if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def print_dataset_summary(df: pd.DataFrame) -> None:
    """Display first 10 rows, dimensions, column names, missing counts, and class balance."""
    print("\n=== First 10 Rows ===")
    print(df.head(10).to_string(index=False))

    print("\n=== Dataset Dimensions ===")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    print("\n=== Column Names ===")
    for idx, col in enumerate(df.columns, start=1):
        print(f"{idx}. {col} ({df[col].dtype})")

    print("\n=== Missing Values Check ===")
    print(df.isna().sum().to_string())

    print("\n=== Class Distribution (service_needed) ===")
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    percentages = (df[TARGET_COLUMN].value_counts(normalize=True).sort_index() * 100).round(2)
    summary_df = pd.DataFrame(
        {
            "label": ["0 (No service required)", "1 (Service required)"],
            "count": [int(counts.get(0, 0)), int(counts.get(1, 0))],
            "percentage (%)": [float(percentages.get(0, 0.0)), float(percentages.get(1, 0.0))],
        }
    )
    print(summary_df.to_string(index=False))


def main() -> None:
    """Generate, clean, save, and summarize the synthetic bus fleet dataset."""
    df = generate_bus_fleet_dataset()
    saved_path = save_dataset(df, BUS_FLEET_DATA_PATH)
    print(f"Dataset saved successfully to: {saved_path}")
    print_dataset_summary(df)


if __name__ == "__main__":
    main()
