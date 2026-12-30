"""Case-study validation module evaluating 8 representative bus test records.

Creates 8 independent test cases spanning healthy, borderline, and high-risk
bus conditions, runs them through the saved Scikit-Learn MLP model, compares
expected vs. actual predicted outcomes without altering predictions, and saves
the resulting test table to `outputs/test_results.csv`.
"""

from pathlib import Path
from typing import Tuple
import pandas as pd

from src.config import FEATURE_COLUMNS, MLP_MODEL_PATH, TEST_RESULTS_CSV_PATH
from src.predict import load_model, predict_maintenance

STATUS_LABELS = {0: "No Service Required", 1: "Service Required"}


def get_eight_test_buses() -> pd.DataFrame:
    """Return 8 independent bus test records with domain-expected outcomes.

    Expected outcomes are defined independently of the ML model based on
    practical fleet maintenance scenarios (healthy vs. worn/breakdown-prone).
    """
    records = [
        {
            "bus_id": "TEST-BUS-01",
            "scenario": "New bus, low mileage, zero breakdowns, low tyre wear",
            "kilometres_since_service": 1200,
            "breakdowns_last_3_months": 0,
            "vehicle_age_years": 2,
            "tyre_wear_percentage": 18.0,
            "expected_service_needed": 0,
        },
        {
            "bus_id": "TEST-BUS-02",
            "scenario": "Young bus, moderate mileage, zero breakdowns, mild tyre wear",
            "kilometres_since_service": 4200,
            "breakdowns_last_3_months": 0,
            "vehicle_age_years": 4,
            "tyre_wear_percentage": 35.0,
            "expected_service_needed": 0,
        },
        {
            "bus_id": "TEST-BUS-03",
            "scenario": "Severe breakdown history (4 breakdowns) on older bus",
            "kilometres_since_service": 3200,
            "breakdowns_last_3_months": 4,
            "vehicle_age_years": 11,
            "tyre_wear_percentage": 72.0,
            "expected_service_needed": 1,
        },
        {
            "bus_id": "TEST-BUS-04",
            "scenario": "Very high mileage (11,500 km), high tyre wear (82%), 2 breakdowns",
            "kilometres_since_service": 11500,
            "breakdowns_last_3_months": 2,
            "vehicle_age_years": 9,
            "tyre_wear_percentage": 82.0,
            "expected_service_needed": 1,
        },
        {
            "bus_id": "TEST-BUS-05",
            "scenario": "Borderline: high mileage (9,200 km) but 0 breakdowns and newer bus",
            "kilometres_since_service": 9200,
            "breakdowns_last_3_months": 0,
            "vehicle_age_years": 3,
            "tyre_wear_percentage": 55.0,
            "expected_service_needed": 1,
        },
        {
            "bus_id": "TEST-BUS-06",
            "scenario": "Borderline: older bus (12 yrs) with 1 breakdown but recently serviced",
            "kilometres_since_service": 1500,
            "breakdowns_last_3_months": 1,
            "vehicle_age_years": 12,
            "tyre_wear_percentage": 48.0,
            "expected_service_needed": 0,
        },
        {
            "bus_id": "TEST-BUS-07",
            "scenario": "Moderate-age bus with 3 recent breakdowns and worn tyres",
            "kilometres_since_service": 5400,
            "breakdowns_last_3_months": 3,
            "vehicle_age_years": 8,
            "tyre_wear_percentage": 68.5,
            "expected_service_needed": 1,
        },
        {
            "bus_id": "TEST-BUS-08",
            "scenario": "Recently serviced bus, 0 breakdowns, moderate age and low wear",
            "kilometres_since_service": 900,
            "breakdowns_last_3_months": 0,
            "vehicle_age_years": 6,
            "tyre_wear_percentage": 26.0,
            "expected_service_needed": 0,
        },
    ]
    return pd.DataFrame(records)


def run_eight_bus_validation(
    model_path: Path = MLP_MODEL_PATH,
    output_csv_path: Path = TEST_RESULTS_CSV_PATH,
) -> Tuple[pd.DataFrame, dict]:
    """Run the 8 independent test records through the trained MLP model and save results."""
    test_cases_df = get_eight_test_buses()
    model = load_model(model_path)

    # Pass only bus_id + input features to predict_maintenance (never expected label)
    input_df = test_cases_df[["bus_id"] + FEATURE_COLUMNS].copy()
    preds_df = predict_maintenance(model, input_df)

    # Merge predictions back in original TEST-BUS-01..08 order
    merged = test_cases_df.merge(
        preds_df[
            [
                "bus_id",
                "predicted_service_needed",
                "predicted_service_status",
                "maintenance_probability_pct",
            ]
        ],
        on="bus_id",
        how="left",
    )

    merged["expected_output"] = merged["expected_service_needed"].map(STATUS_LABELS)
    merged["predicted_output"] = merged["predicted_service_status"]
    merged["pass_fail"] = [
        "Pass" if int(exp) == int(pred) else "Fail"
        for exp, pred in zip(
            merged["expected_service_needed"], merged["predicted_service_needed"]
        )
    ]

    results_df = merged[
        [
            "bus_id",
            "scenario",
            "kilometres_since_service",
            "breakdowns_last_3_months",
            "vehicle_age_years",
            "tyre_wear_percentage",
            "expected_output",
            "predicted_output",
            "maintenance_probability_pct",
            "pass_fail",
        ]
    ].copy()

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_csv_path, index=False)

    pass_count = int((results_df["pass_fail"] == "Pass").sum())
    fail_count = int((results_df["pass_fail"] == "Fail").sum())
    summary = {
        "total_cases": len(results_df),
        "passed": pass_count,
        "failed": fail_count,
        "accuracy_pct": round(pass_count / len(results_df) * 100.0, 2),
    }
    return results_df, summary


def main() -> None:
    """Execute the 8-bus validation suite and print the comparison table."""
    results_df, summary = run_eight_bus_validation()

    print(f"Saved 8-bus validation results to: {TEST_RESULTS_CSV_PATH}")
    print("\n=== 8-Bus Case Study Validation Table ===")
    display_cols = [
        "bus_id",
        "expected_output",
        "predicted_output",
        "maintenance_probability_pct",
        "pass_fail",
    ]
    print(results_df[display_cols].to_string(index=False))
    print(
        f"\nSummary: {summary['passed']}/{summary['total_cases']} matched expected outcomes "
        f"({summary['accuracy_pct']}%), {summary['failed']} differed."
    )


if __name__ == "__main__":
    main()
