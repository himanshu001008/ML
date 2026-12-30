"""Streamlit web application for Bus Fleet Maintenance Predictor.

Launch from the project root on macOS using:
    streamlit run app/streamlit_app.py
"""

from datetime import date, timedelta
import os
from pathlib import Path
import sys
from typing import Optional, Tuple

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure Matplotlib uses a writable config directory
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.calendar_exporter import (
    build_maintenance_calendar_df,
    calendar_df_to_csv_bytes,
    export_maintenance_calendar_csv,
    generate_ics_content,
)
from src.config import (
    BUS_FLEET_DATA_PATH,
    CHARTS_DIR,
    FEATURE_COLUMNS,
    MAINTENANCE_CALENDAR_CSV_PATH,
    MLP_MODEL_PATH,
    MODEL_COMPARISON_PATH,
)
from src.predict import (
    CSVValidationError,
    load_model,
    predict_maintenance,
    select_latest_bus_snapshot,
    validate_fleet_csv,
)
from src.visualizations import (
    plot_bus_wise_predictions,
    plot_feature_analysis_by_prediction,
    plot_prediction_distribution,
)

SAFETY_WARNING_TEXT = (
    "Machine Learning predictions are decision-support recommendations. "
    "A qualified mechanic must inspect and confirm every maintenance job."
)


def _apply_custom_styling() -> None:
    """Apply subtle, clean spacing and KPI card styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 10px;
            padding: 12px 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_mlp_model():
    """Load and cache the saved Scikit-Learn MLP pipeline via Joblib."""
    return load_model(MLP_MODEL_PATH)


@st.cache_data
def load_default_dataset() -> pd.DataFrame:
    """Load the default synthetic bus fleet CSV from data/bus_fleet.csv."""
    return pd.read_csv(BUS_FLEET_DATA_PATH)


@st.cache_data
def load_model_comparison() -> Optional[pd.DataFrame]:
    """Load saved model comparison metrics if available."""
    if MODEL_COMPARISON_PATH.exists():
        return pd.read_csv(MODEL_COMPARISON_PATH)
    return None


def _load_and_validate_input(
    uploaded_file,
) -> Tuple[Optional[pd.DataFrame], str, list]:
    """Load either the uploaded CSV or default dataset and validate its schema."""
    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
            cleaned_df, warnings = validate_fleet_csv(raw_df)
            return cleaned_df, f"Uploaded file: {uploaded_file.name}", warnings
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            st.error(
                "Could not read the uploaded file as a valid CSV. "
                "Please ensure the file is a UTF-8 comma-separated (.csv) file."
            )
            return None, "", []
        except CSVValidationError as err:
            st.error(f"Invalid CSV format: {err}")
            return None, "", []
        except Exception as err:  # pragma: no cover - defensive fallback
            st.error(f"Unexpected error while reading uploaded CSV: {err}")
            return None, "", []

    # Fallback to built-in synthetic fleet dataset
    if not BUS_FLEET_DATA_PATH.exists():
        st.error(
            f"Default dataset not found at '{BUS_FLEET_DATA_PATH}'. "
            "Upload a CSV in the sidebar or run `python -m src.data_generator`."
        )
        return None, "", []

    raw_df = load_default_dataset()
    cleaned_df, warnings = validate_fleet_csv(raw_df)
    return cleaned_df, "Default dataset: data/bus_fleet.csv", warnings


def _render_kpi_cards(predictions_df: pd.DataFrame) -> None:
    """Render top-level fleet health KPI metrics."""
    total_buses = len(predictions_df)
    service_needed_count = int((predictions_df["predicted_service_needed"] == 1).sum())
    no_service_count = total_buses - service_needed_count
    risk_pct = (service_needed_count / total_buses * 100.0) if total_buses > 0 else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Buses", f"{total_buses}")
    col2.metric("Buses Requiring Service", f"{service_needed_count}")
    col3.metric("Buses Not Requiring Service", f"{no_service_count}")
    col4.metric("Maintenance Risk %", f"{risk_pct:.1f}%")


def _render_dashboard_page(predictions_df: pd.DataFrame, source_label: str) -> None:
    """Render KPI summary cards and interactive prediction table."""
    st.subheader("Fleet Maintenance Dashboard")
    st.caption(f"Data source: {source_label}")

    _render_kpi_cards(predictions_df)
    st.markdown("---")

    st.subheader("Bus-Level Maintenance Predictions (MLPClassifier)")
    status_filter = st.selectbox(
        "Filter by Predicted Status",
        options=["All Buses", "Service Required", "No Service Required"],
        index=0,
    )

    filtered_df = predictions_df.copy()
    if status_filter != "All Buses":
        filtered_df = filtered_df[
            filtered_df["predicted_service_status"] == status_filter
        ]

    # Select clean display columns (keep week if present, never expose ground-truth label as input)
    display_cols = ["bus_id"]
    if "week" in filtered_df.columns:
        display_cols.append("week")
    display_cols.extend(
        FEATURE_COLUMNS
        + [
            "predicted_service_status",
            "maintenance_probability_pct",
            "risk_level",
        ]
    )

    st.dataframe(
        filtered_df[display_cols],
        width="stretch",
        hide_index=True,
    )


def _render_visualisations_page(predictions_df: pd.DataFrame) -> None:
    """Render Matplotlib charts for distribution, bus-wise predictions, and features."""
    st.subheader("Fleet Maintenance Visualisations")

    col1, col2 = st.columns([1, 1.3])
    with col1:
        st.markdown("#### Maintenance Distribution")
        fig_dist = plot_prediction_distribution(predictions_df)
        st.pyplot(fig_dist)
        plt.close(fig_dist)

    with col2:
        st.markdown("#### Bus-Wise Maintenance Predictions")
        fig_bus = plot_bus_wise_predictions(predictions_df)
        st.pyplot(fig_bus)
        plt.close(fig_bus)

    st.markdown("---")
    st.markdown("#### Feature Analysis by Predicted Service Status")
    fig_feat = plot_feature_analysis_by_prediction(predictions_df)
    st.pyplot(fig_feat)
    plt.close(fig_feat)


def _render_model_info_page() -> None:
    """Display MLPClassifier vs LogisticRegression comparison and Recall explanation."""
    st.subheader("Model Information & Evaluation Comparison")
    st.write(
        "This application uses a **Scikit-Learn Pipeline** (`StandardScaler` + `MLPClassifier`) "
        "saved with **Joblib** (`models/mlp_pipeline.joblib`), benchmarked against a "
        "**LogisticRegression** baseline using an 80:20 stratified train/test split (`random_state=42`)."
    )

    comparison_df = load_model_comparison()
    if comparison_df is not None and not comparison_df.empty:
        # Highlight Recall metrics side-by-side
        mlp_row = comparison_df[comparison_df["Model"] == "MLPClassifier"]
        lr_row = comparison_df[comparison_df["Model"] == "LogisticRegression"]

        col1, col2, col3 = st.columns(3)
        if not mlp_row.empty:
            col1.metric(
                "MLPClassifier Recall (Primary)",
                f"{float(mlp_row['Recall'].iloc[0]):.4f}",
                help="Proportion of actual maintenance-needing buses correctly caught.",
            )
            col2.metric(
                "MLPClassifier F1-Score",
                f"{float(mlp_row['F1-Score'].iloc[0]):.4f}",
            )
        if not lr_row.empty:
            col3.metric(
                "LogisticRegression Recall (Baseline)",
                f"{float(lr_row['Recall'].iloc[0]):.4f}",
            )

        st.markdown("#### Model Comparison Table")
        st.dataframe(comparison_df, width="stretch", hide_index=True)
    else:
        st.info(
            "Model comparison metrics file (`outputs/model_comparison.csv`) was not found. "
            "Run `python -m src.train_model` to generate evaluation metrics."
        )

    st.info(
        "**Why Recall Is Prioritized:** A False Negative predicts *No Service Required* when a bus "
        "genuinely needs maintenance, creating breakdown and passenger safety risks. Higher Recall "
        "reduces missed maintenance jobs."
    )

    comparison_chart = CHARTS_DIR / "05_model_comparison.png"
    if comparison_chart.exists():
        st.markdown("#### Test Set Metrics & Confusion Matrices")
        st.image(str(comparison_chart), width="stretch")


def _render_calendar_export_page(predictions_df: pd.DataFrame) -> None:
    """Build and export a 7-day maintenance schedule for service-needed buses."""
    st.subheader("7-Day Maintenance Calendar Export")
    st.write(
        "Generates a reproducible **7-day preventive maintenance schedule** for buses "
        "predicted as **Service Required** by the MLP model, prioritizing higher-risk "
        "buses earlier while balancing jobs evenly across the week."
    )
    st.info(
        "Note: Suggested maintenance dates are preventive scheduling recommendations "
        "based on model risk predictions—they do **not** predict exact mechanical failure dates."
    )

    start_date = st.date_input(
        "7-Day Schedule Start Date",
        value=date.today() + timedelta(days=1),
    )

    calendar_df = build_maintenance_calendar_df(
        predictions_df,
        start_date=start_date,
        schedule_days=7,
    )

    # Persist the generated schedule to outputs/maintenance_calendar.csv
    export_maintenance_calendar_csv(calendar_df, MAINTENANCE_CALENDAR_CSV_PATH)

    if calendar_df.empty:
        st.success(
            "No buses are currently predicted to require service. "
            "No maintenance jobs need to be scheduled over the next 7 days."
        )
        st.download_button(
            label="Download Empty Calendar Template (CSV)",
            data=calendar_df_to_csv_bytes(calendar_df),
            file_name="maintenance_calendar.csv",
            mime="text/csv",
        )
        return

    high_priority_count = int((calendar_df["maintenance_priority"] == "High").sum())
    end_date = start_date + timedelta(days=6)

    c1, c2, c3 = st.columns(3)
    c1.metric("Scheduled Maintenance Jobs", f"{len(calendar_df)}")
    c2.metric("High Priority Buses", f"{high_priority_count}")
    c3.metric("Schedule Window", f"{start_date.isoformat()} to {end_date.isoformat()}")

    st.dataframe(calendar_df, width="stretch", hide_index=True)
    st.caption(f"Saved automatically to `{MAINTENANCE_CALENDAR_CSV_PATH}`")

    csv_bytes = calendar_df_to_csv_bytes(calendar_df)
    ics_text = generate_ics_content(calendar_df)

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Download Maintenance Calendar (CSV)",
            data=csv_bytes,
            file_name="maintenance_calendar.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            label="Download Calendar Events (.ics)",
            data=ics_text,
            file_name="maintenance_calendar.ics",
            mime="text/calendar",
            width="stretch",
        )


def main() -> None:
    """Entry point for the Streamlit dashboard."""
    st.set_page_config(
        page_title="Bus Fleet Maintenance Predictor",
        page_icon="🚌",
        layout="wide",
    )
    _apply_custom_styling()

    # Header & mandatory safety warning
    st.title("Bus Fleet Maintenance Predictor with Maintenance Calendar Export")
    st.warning(SAFETY_WARNING_TEXT)

    # Sidebar navigation & CSV upload controls
    st.sidebar.title("Navigation")
    selected_page = st.sidebar.radio(
        "Go to section",
        options=[
            "Dashboard & Predictions",
            "Visualisations",
            "Model Information",
            "Calendar Export",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Fleet Data Input")
    uploaded_file = st.sidebar.file_uploader(
        "Upload Fleet CSV",
        type=["csv"],
        help=(
            "Required columns: bus_id, kilometres_since_service, "
            "breakdowns_last_3_months, vehicle_age_years, tyre_wear_percentage"
        ),
    )

    # Provide a downloadable sample CSV template for easy testing
    sample_template = pd.DataFrame(
        [
            {
                "bus_id": "BUS-101",
                "kilometres_since_service": 9200,
                "breakdowns_last_3_months": 2,
                "vehicle_age_years": 9,
                "tyre_wear_percentage": 74.5,
            },
            {
                "bus_id": "BUS-102",
                "kilometres_since_service": 1800,
                "breakdowns_last_3_months": 0,
                "vehicle_age_years": 3,
                "tyre_wear_percentage": 22.0,
            },
        ]
    )
    st.sidebar.download_button(
        label="Download Sample CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="sample_bus_fleet_template.csv",
        mime="text/csv",
    )

    # Load & validate fleet CSV
    cleaned_df, source_label, load_warnings = _load_and_validate_input(uploaded_file)
    if cleaned_df is None:
        return

    for warn_msg in load_warnings:
        st.info(warn_msg)

    # If multiple rows exist for the same bus (e.g. multi-week history), allow snapshot toggle
    has_multiple_rows_per_bus = cleaned_df["bus_id"].duplicated().any()
    if has_multiple_rows_per_bus:
        scope = st.sidebar.radio(
            "Dataset Scope",
            options=["Latest Snapshot per Bus", "All Bus-Week Records"],
            index=0,
            help="Use 'Latest Snapshot per Bus' for current fleet status (1 row per bus).",
        )
        if scope == "Latest Snapshot per Bus":
            active_df = select_latest_bus_snapshot(cleaned_df)
            source_label = f"{source_label} (Latest snapshot: {len(active_df)} unique buses)"
        else:
            active_df = cleaned_df
            source_label = f"{source_label} (All {len(active_df)} records)"
    else:
        active_df = cleaned_df

    # Load saved MLP pipeline and run predictions
    try:
        mlp_model = get_mlp_model()
        predictions_df = predict_maintenance(mlp_model, active_df)
    except FileNotFoundError as err:
        st.error(str(err))
        return
    except Exception as err:  # pragma: no cover - defensive fallback
        st.error(f"Prediction failed: {err}")
        return

    # Render selected section
    if selected_page == "Dashboard & Predictions":
        _render_dashboard_page(predictions_df, source_label)
    elif selected_page == "Visualisations":
        _render_visualisations_page(predictions_df)
    elif selected_page == "Model Information":
        _render_model_info_page()
    elif selected_page == "Calendar Export":
        _render_calendar_export_page(predictions_df)


if __name__ == "__main__":
    main()
