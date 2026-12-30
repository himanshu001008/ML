"""7-Day Maintenance Calendar generation and export module.

Responsibilities:
- Filter buses predicted as `Service Required` (`predicted_service_needed == 1`)
  by the trained MLP model.
- Assign a deterministic `maintenance_priority` (`High`, `Medium`, `Standard`).
- Reproducibly distribute maintenance jobs across the next 7 days (starting from
  `start_date`), placing higher-priority buses on earlier days while balancing
  daily workload evenly across the 7-day window.
- Export the schedule to `outputs/maintenance_calendar.csv` (and optional `.ics`).
- Gracefully handle the case where 0 buses require service.

Note: Suggested dates are scheduling recommendations for preventive workshop
inspection—they do not represent exact mechanical failure dates.
"""

from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional
import pandas as pd

from src.config import (
    BUS_FLEET_DATA_PATH,
    MAINTENANCE_CALENDAR_CSV_PATH,
    MLP_MODEL_PATH,
)
from src.predict import load_model, predict_maintenance, select_latest_bus_snapshot

CALENDAR_COLUMNS: List[str] = [
    "bus_id",
    "predicted_service_status",
    "suggested_maintenance_date",
    "kilometres_since_service",
    "breakdowns_last_3_months",
    "maintenance_priority",
    "maintenance_probability_pct",
]


def assign_maintenance_priority(row: pd.Series) -> str:
    """Assign a reproducible priority tier using probability, breakdowns, and mileage."""
    prob = float(row.get("maintenance_probability_pct", 0.0))
    breakdowns = int(row.get("breakdowns_last_3_months", 0))
    km = float(row.get("kilometres_since_service", 0.0))

    if prob >= 75.0 or breakdowns >= 3 or km >= 10000:
        return "High"
    if prob >= 60.0 or breakdowns >= 1 or km >= 6000:
        return "Medium"
    return "Standard"


def _compute_7_day_offsets(total_jobs: int, num_days: int = 7) -> List[int]:
    """Return balanced day offsets in [0, num_days - 1] preserving priority order.

    Examples (num_days=7):
    - total_jobs = 4  -> [0, 1, 2, 3] (1 bus per day, earliest days first)
    - total_jobs = 10 -> [0, 0, 1, 1, 2, 2, 3, 4, 5, 6] (all 7 days balanced;
                         highest-priority buses placed on earlier days)
    """
    if total_jobs <= 0:
        return []

    base, remainder = divmod(total_jobs, num_days)
    offsets: List[int] = []
    for day_idx in range(num_days):
        count_for_day = base + (1 if day_idx < remainder else 0)
        offsets.extend([day_idx] * count_for_day)
    return offsets


def build_maintenance_calendar_df(
    predictions_df: pd.DataFrame,
    start_date: Optional[date] = None,
    schedule_days: int = 7,
) -> pd.DataFrame:
    """Build a 7-day maintenance schedule for buses predicted to need service.

    Args:
        predictions_df: Output DataFrame from `predict_maintenance`.
        start_date: First day of the 7-day scheduling window (default: tomorrow).
        schedule_days: Number of days to distribute jobs across (default: 7).

    Returns:
        A DataFrame with `CALENDAR_COLUMNS`. Returns an empty DataFrame with
        the exact schema if no buses require service.
    """
    if start_date is None:
        start_date = date.today() + timedelta(days=1)

    if schedule_days < 1:
        schedule_days = 7

    if predictions_df is None or predictions_df.empty:
        return pd.DataFrame(columns=CALENDAR_COLUMNS)

    # Step 1: Select only buses predicted as needing maintenance
    service_due = predictions_df[
        predictions_df["predicted_service_needed"] == 1
    ].copy()

    # Step 2: Handle case where no buses require service
    if service_due.empty:
        return pd.DataFrame(columns=CALENDAR_COLUMNS)

    # Step 3: Sort reproducibly so highest-risk/most-worn buses are scheduled earliest
    service_due = service_due.sort_values(
        by=[
            "maintenance_probability_pct",
            "breakdowns_last_3_months",
            "kilometres_since_service",
            "bus_id",
        ],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    # Step 4: Distribute jobs across the 7-day window
    day_offsets = _compute_7_day_offsets(len(service_due), num_days=schedule_days)

    schedule_rows = []
    for idx, (_, row) in enumerate(service_due.iterrows()):
        suggested_date = start_date + timedelta(days=day_offsets[idx])
        priority = assign_maintenance_priority(row)

        schedule_rows.append(
            {
                "bus_id": str(row["bus_id"]),
                "predicted_service_status": str(row["predicted_service_status"]),
                "suggested_maintenance_date": suggested_date.isoformat(),
                "kilometres_since_service": int(row["kilometres_since_service"]),
                "breakdowns_last_3_months": int(row["breakdowns_last_3_months"]),
                "maintenance_priority": priority,
                "maintenance_probability_pct": float(row["maintenance_probability_pct"]),
            }
        )

    return pd.DataFrame(schedule_rows, columns=CALENDAR_COLUMNS)


def calendar_df_to_csv_bytes(calendar_df: pd.DataFrame) -> bytes:
    """Serialize the maintenance calendar DataFrame to UTF-8 CSV bytes."""
    return calendar_df.to_csv(index=False).encode("utf-8")


def export_maintenance_calendar_csv(
    calendar_df: pd.DataFrame,
    output_path: Path = MAINTENANCE_CALENDAR_CSV_PATH,
) -> Path:
    """Save the 7-day maintenance schedule CSV to `outputs/maintenance_calendar.csv`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    calendar_df.to_csv(output_path, index=False)
    return output_path


def generate_ics_content(calendar_df: pd.DataFrame) -> str:
    """Generate RFC 5545 (.ics) calendar text for scheduled maintenance jobs."""
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Bus Fleet Maintenance Predictor//College ML Project//EN",
        "CALSCALE:GREGORIAN",
    ]

    if calendar_df is not None and not calendar_df.empty:
        for idx, row in calendar_df.iterrows():
            event_date = date.fromisoformat(str(row["suggested_maintenance_date"]))
            dt_start = event_date.strftime("%Y%m%d")
            dt_end = (event_date + timedelta(days=1)).strftime("%Y%m%d")
            bus_id = str(row["bus_id"])
            priority = row["maintenance_priority"]
            prob = float(row["maintenance_probability_pct"])
            km = int(row["kilometres_since_service"])
            breakdowns = int(row["breakdowns_last_3_months"])

            lines.extend(
                [
                    "BEGIN:VEVENT",
                    f"UID:{bus_id}-{dt_start}-{idx}@bus-fleet-predictor",
                    f"DTSTART;VALUE=DATE:{dt_start}",
                    f"DTEND;VALUE=DATE:{dt_end}",
                    f"SUMMARY:Bus Maintenance - {bus_id} ({priority} Priority)",
                    (
                        f"DESCRIPTION:Suggested inspection date (not an exact failure date). "
                        f"Risk: {prob:.1f}% | Km since service: {km} | "
                        f"Breakdowns (3m): {breakdowns}. Mechanic confirmation required."
                    ),
                    "END:VEVENT",
                ]
            )

    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def export_maintenance_calendar(
    schedule_df: pd.DataFrame, output_path: Path
) -> Path:
    """Write an .ics calendar file to `output_path` and return the path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ics_text = generate_ics_content(schedule_df)
    output_path.write_text(ics_text, encoding="utf-8")
    return output_path


def generate_and_export_default_calendar(
    data_path: Path = BUS_FLEET_DATA_PATH,
    model_path: Path = MLP_MODEL_PATH,
    output_csv_path: Path = MAINTENANCE_CALENDAR_CSV_PATH,
    start_date: Optional[date] = None,
) -> pd.DataFrame:
    """Load default fleet snapshot, predict with MLP model, and export 7-day CSV."""
    df = pd.read_csv(data_path)
    snapshot_df = select_latest_bus_snapshot(df)
    model = load_model(model_path)
    predictions_df = predict_maintenance(model, snapshot_df)

    calendar_df = build_maintenance_calendar_df(
        predictions_df,
        start_date=start_date,
        schedule_days=7,
    )
    export_maintenance_calendar_csv(calendar_df, output_path=output_csv_path)
    return calendar_df


def main() -> None:
    """CLI entry point to generate and summarize `outputs/maintenance_calendar.csv`."""
    calendar_df = generate_and_export_default_calendar()
    print(f"Exported 7-day maintenance calendar to: {MAINTENANCE_CALENDAR_CSV_PATH}")

    if calendar_df.empty:
        print("No buses require service in the current fleet snapshot.")
    else:
        print(f"Total scheduled maintenance jobs: {len(calendar_df)}")
        print("\n=== Scheduled Maintenance Calendar (Next 7 Days) ===")
        print(calendar_df.to_string(index=False))
        print("\n=== Jobs Per Suggested Date ===")
        print(calendar_df["suggested_maintenance_date"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
