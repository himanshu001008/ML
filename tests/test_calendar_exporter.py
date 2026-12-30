"""Unit tests for the 7-day maintenance calendar generator and exporters."""

from datetime import date
import pandas as pd

from src.calendar_exporter import (
    CALENDAR_COLUMNS,
    build_maintenance_calendar_df,
    calendar_df_to_csv_bytes,
    export_maintenance_calendar,
    export_maintenance_calendar_csv,
    generate_ics_content,
)


def _sample_predictions(num_service_needed: int = 10) -> pd.DataFrame:
    rows = []
    for i in range(1, num_service_needed + 1):
        rows.append(
            {
                "bus_id": f"BUS-{i:03d}",
                "kilometres_since_service": 4000 + i * 700,
                "breakdowns_last_3_months": i % 4,
                "predicted_service_needed": 1,
                "predicted_service_status": "Service Required",
                "maintenance_probability_pct": round(52.0 + i * 4.2, 1),
            }
        )
    # Add a bus that does NOT need service to confirm it is excluded
    rows.append(
        {
            "bus_id": "BUS-999",
            "kilometres_since_service": 1200,
            "breakdowns_last_3_months": 0,
            "predicted_service_needed": 0,
            "predicted_service_status": "No Service Required",
            "maintenance_probability_pct": 12.0,
        }
    )
    return pd.DataFrame(rows)


def test_7_day_distribution_and_reproducibility() -> None:
    """Jobs are reproducibly distributed across 7 days, highest risk earliest."""
    preds = _sample_predictions(num_service_needed=10)
    start = date(2026, 12, 20)

    cal_1 = build_maintenance_calendar_df(preds, start_date=start, schedule_days=7)
    cal_2 = build_maintenance_calendar_df(preds, start_date=start, schedule_days=7)

    pd.testing.assert_frame_equal(cal_1, cal_2)
    assert list(cal_1.columns) == CALENDAR_COLUMNS
    assert len(cal_1) == 10
    assert "BUS-999" not in cal_1["bus_id"].values

    # All 7 days in the window should be used when 10 jobs exist
    unique_dates = sorted(cal_1["suggested_maintenance_date"].unique())
    assert len(unique_dates) == 7
    assert unique_dates[0] == "2026-12-20"
    assert unique_dates[-1] == "2026-12-26"

    # Highest probability bus is scheduled on Day 1 with High priority
    assert cal_1.iloc[0]["bus_id"] == "BUS-010"
    assert cal_1.iloc[0]["suggested_maintenance_date"] == "2026-12-20"
    assert cal_1.iloc[0]["maintenance_priority"] == "High"


def test_no_buses_require_service_handled_gracefully(tmp_path) -> None:
    """When 0 buses need service, return empty structured DataFrame and valid exports."""
    no_service_preds = pd.DataFrame(
        [
            {
                "bus_id": "BUS-001",
                "kilometres_since_service": 1100,
                "breakdowns_last_3_months": 0,
                "predicted_service_needed": 0,
                "predicted_service_status": "No Service Required",
                "maintenance_probability_pct": 18.0,
            }
        ]
    )

    cal_df = build_maintenance_calendar_df(
        no_service_preds, start_date=date(2026, 12, 20)
    )
    assert cal_df.empty
    assert list(cal_df.columns) == CALENDAR_COLUMNS

    csv_out = export_maintenance_calendar_csv(cal_df, tmp_path / "maintenance_calendar.csv")
    assert csv_out.exists()
    reloaded = pd.read_csv(csv_out)
    assert reloaded.empty
    assert list(reloaded.columns) == CALENDAR_COLUMNS

    ics_text = generate_ics_content(cal_df)
    assert "BEGIN:VCALENDAR" in ics_text
    assert "BEGIN:VEVENT" not in ics_text


def test_calendar_csv_bytes_and_ics_file_export(tmp_path) -> None:
    """CSV bytes and .ics file contain expected scheduled bus details."""
    preds = _sample_predictions(num_service_needed=3)
    cal_df = build_maintenance_calendar_df(preds, start_date=date(2026, 12, 20))

    csv_text = calendar_df_to_csv_bytes(cal_df).decode("utf-8")
    assert "bus_id,predicted_service_status,suggested_maintenance_date" in csv_text
    assert "BUS-003" in csv_text

    ics_path = export_maintenance_calendar(cal_df, tmp_path / "schedule.ics")
    assert ics_path.exists()
    content = ics_path.read_text(encoding="utf-8")
    assert "SUMMARY:Bus Maintenance - BUS-003" in content
