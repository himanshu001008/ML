"""End-to-end Streamlit AppTest suite for app/streamlit_app.py."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

import src.config as config
from app.streamlit_app import SAFETY_WARNING_TEXT

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def test_streamlit_dashboard_and_navigation(tmp_path, monkeypatch) -> None:
    """Verify every page in app/streamlit_app.py renders and interacts cleanly."""
    # Keep test writes isolated from outputs/maintenance_calendar.csv
    monkeypatch.setattr(config, "MAINTENANCE_CALENDAR_CSV_PATH", tmp_path / "maintenance_calendar.csv")

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    assert not at.exception
    assert any(SAFETY_WARNING_TEXT in w.value for w in at.warning)

    # Dashboard page: 4 KPI metrics + prediction dataframe
    assert len(at.metric) == 4
    metric_labels = [m.label for m in at.metric]
    assert metric_labels == [
        "Total Buses",
        "Buses Requiring Service",
        "Buses Not Requiring Service",
        "Maintenance Risk %",
    ]
    assert at.metric[0].value == "30"
    assert len(at.dataframe) >= 1

    # Test status filter and dataset scope switching
    at.selectbox[0].set_value("Service Required").run()
    assert not at.exception
    at.sidebar.radio[1].set_value("All Bus-Week Records").run()
    assert not at.exception
    assert at.metric[0].value == "600"

    # Switch to Visualisations page
    at.sidebar.radio[0].set_value("Visualisations").run()
    assert not at.exception

    # Switch to Model Information page
    at.sidebar.radio[0].set_value("Model Information").run()
    assert not at.exception
    assert len(at.dataframe) >= 1

    # Switch to Calendar Export page and verify download buttons
    at.sidebar.radio[0].set_value("Calendar Export").run()
    assert not at.exception
    assert len(at.dataframe) >= 1
    assert any("maintenance_calendar.csv" in c.value for c in at.caption)
    # 1 sample CSV template download in sidebar + 2 calendar download buttons (CSV & ICS)
    assert len(at.get("download_button")) >= 3


def test_streamlit_csv_upload_and_calendar_download_flow(tmp_path, monkeypatch) -> None:
    """Verify uploading a custom fleet CSV predicts buses and builds calendar download."""
    monkeypatch.setattr(config, "MAINTENANCE_CALENDAR_CSV_PATH", tmp_path / "uploaded_calendar.csv")

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    uploaded_csv = (
        "bus_id,kilometres_since_service,breakdowns_last_3_months,vehicle_age_years,tyre_wear_percentage\n"
        "UP-01,11500,4,12,85.0\n"
        "UP-02,900,0,2,15.0\n"
    ).encode("utf-8")

    at.sidebar.file_uploader[0].upload("custom_fleet.csv", uploaded_csv, mime_type="text/csv").run()
    assert not at.exception
    assert not at.error
    assert at.metric[0].value == "2"
    assert at.metric[1].value == "1"
    assert at.metric[2].value == "1"

    # Switch to Calendar Export and confirm CSV export includes UP-01
    at.sidebar.radio[0].set_value("Calendar Export").run()
    assert not at.exception
    assert (tmp_path / "uploaded_calendar.csv").exists()
    exported_text = (tmp_path / "uploaded_calendar.csv").read_text(encoding="utf-8")
    assert "UP-01" in exported_text
    assert "UP-02" not in exported_text
