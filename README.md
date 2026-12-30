# Bus Fleet Maintenance Predictor with Maintenance Calendar Export

A complete, modular Machine Learning application that predicts whether buses in a transit fleet require preventive maintenance (`service_needed`: `0` or `1`), compares **MLPClassifier** against a **LogisticRegression** baseline, provides an interactive **Streamlit** dashboard with custom CSV upload, and exports a reproducible **7-day maintenance calendar** (CSV and `.ics`).

> **Disclaimer / Safety Warning:**  
> *Machine Learning predictions are decision-support recommendations. A qualified mechanic must inspect and confirm every maintenance job.*

---

## Objectives

1. Generate a reproducible synthetic bus-week maintenance dataset (`600` records across `30` buses and `20` weeks) with realistic risk patterns and noise.
2. Perform Exploratory Data Analysis (EDA) and leakage-free preprocessing (`StandardScaler` inside Scikit-Learn `Pipeline`, excluding `bus_id`, `week`, and `service_needed` from `X`).
3. Train and compare **MLPClassifier (Multi-Layer Perceptron)** and **LogisticRegression** using an 80:20 stratified split, prioritizing **Recall** to minimize missed maintenance jobs.
4. Build a beginner-friendly Streamlit web dashboard for KPI tracking, custom CSV upload/validation, visual analytics, and 7-day maintenance calendar export.
5. Validate the end-to-end system with an independent **8-bus test table** (`outputs/test_results.csv`) and automated `pytest` unit/UI tests.

---

## Key Features

- **Synthetic Fleet Generator (`src/data_generator.py`):** Reproducible (`seed=42`) 600-row dataset saved to `data/bus_fleet.csv`.
- **10-Step EDA & Preprocessing (`src/eda.py`, `src/data_preprocessing.py`):** Quality checks, descriptive stats, correlation heatmap, feature/target separation, and z-score standardization.
- **Model Training & Persistence (`src/train_model.py`):** Leakage-free Scikit-Learn `Pipeline`s saved via Joblib (`models/mlp_pipeline.joblib` and `models/logistic_regression_pipeline.joblib`).
- **Streamlit Dashboard (`app/streamlit_app.py`):**
  - Fleet KPIs (`Total Buses`, `Buses Requiring Service`, `Buses Not Requiring Service`, `Maintenance Risk %`)
  - Custom CSV upload with schema validation and friendly error handling
  - Bus-level predictions (`Service Required` / `No Service Required`, probability %, risk level)
  - Model comparison view and Matplotlib visualisations
  - 7-day Maintenance Calendar export (`st.download_button` for `.csv` and `.ics`)
- **Validation Suite (`src/validation_suite.py`):** Evaluates 8 independent bus scenarios and saves results to `outputs/test_results.csv`.

---

## Technologies Used

- **Language:** Python 3.12 (compatible with Python 3.10+)
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning & Persistence:** Scikit-Learn (`Pipeline`, `StandardScaler`, `MLPClassifier`, `LogisticRegression`), Joblib
- **Visualization:** Matplotlib
- **Web Dashboard:** Streamlit
- **Calendar Export:** CSV (Pandas) and RFC 5545 `.ics` (Python standard library)
- **Testing & Exploration:** Pytest, Jupyter Notebook

---

## Verified Model Comparison Results

Evaluated on the held-out 20% stratified test split (`120` records, `random_state=42`):

| Model | Accuracy | Precision | Recall | F1-Score | False Negatives | False Positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LogisticRegression** | 0.7167 | 0.6286 | 0.5116 | 0.5641 | 21 | 13 |
| **MLPClassifier** | 0.7083 | 0.6000 | **0.5581** | **0.5783** | **19** | 16 |

- **8-Bus Case Study Validation (`outputs/test_results.csv`):** `7/8` matched expected outcomes (`87.5%`), `1` borderline mismatch (`TEST-BUS-05`).
- **Automated Tests (`pytest -v`):** `23 passed` across data generation, preprocessing, model training, CSV validation, 7-day calendar export, Streamlit `AppTest`, and edge cases.

---

## Project Structure

```text
ML/
├── .gitignore
├── PROJECT_REPORT.md         # Full academic ML case study report (B.Tech submission)
├── README.md
├── SETUP_GUIDE.md            # Detailed macOS Python virtual environment setup guide
├── requirements.txt
├── data/
│   ├── bus_fleet.csv         # Generated synthetic bus-week dataset (600 records)
│   ├── raw/
│   └── processed/            # Cleaned and standardized CSVs
├── models/
│   ├── logistic_regression_pipeline.joblib
│   └── mlp_pipeline.joblib
├── notebooks/
│   └── 01_eda_and_prototyping.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py             # Centralized paths, columns, and RANDOM_STATE=42
│   ├── data_generator.py     # Reproducible synthetic bus-week dataset generator
│   ├── data_preprocessing.py # Quality checks, cleaning, and X/y separation
│   ├── eda.py                # 10-step EDA & preprocessing runner
│   ├── train_model.py        # Stratified split, Pipeline training, metrics & Joblib save
│   ├── predict.py            # CSV validation and MLP model inference
│   ├── visualizations.py     # Matplotlib charts for EDA, dashboard & model comparison
│   ├── calendar_exporter.py  # 7-day maintenance calendar CSV & .ics exporter
│   └── validation_suite.py   # 8-bus case study validation table generator
├── app/
│   ├── __init__.py
│   └── streamlit_app.py      # Interactive Streamlit dashboard and export UI
├── outputs/
│   ├── maintenance_calendar.csv # 7-day maintenance schedule for service-due buses
│   ├── model_comparison.csv  # MLPClassifier vs LogisticRegression metrics
│   ├── test_results.csv      # 8-bus validation table (expected vs predicted)
│   ├── calendars/
│   └── charts/               # Saved Matplotlib EDA and model comparison PNGs
└── tests/
    ├── __init__.py
    ├── test_data_generator.py
    ├── test_preprocessing.py
    ├── test_model.py
    ├── test_predict.py
    ├── test_calendar_exporter.py
    ├── test_streamlit_app.py
    └── test_validation_and_edge_cases.py
```

---

## Installation & Setup (macOS)

For detailed virtual environment troubleshooting, see [SETUP_GUIDE.md](SETUP_GUIDE.md).

```bash
cd /Users/himanshukatiyara/ML
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Execution Commands (macOS)

*(Run from the project root with `.venv` activated.)*

```bash
# 1. Generate the synthetic bus fleet dataset (600 rows)
python -m src.data_generator

# 2. Run Exploratory Data Analysis & preprocessing (generates charts in outputs/charts/)
python -m src.eda

# 3. Train & compare LogisticRegression vs MLPClassifier (saves .joblib pipelines)
python -m src.train_model

# 4. Generate 7-day maintenance calendar CSV (outputs/maintenance_calendar.csv)
python -m src.calendar_exporter

# 5. Run the 8-bus validation table (outputs/test_results.csv)
python -m src.validation_suite

# 6. Launch the Streamlit web dashboard
streamlit run app/streamlit_app.py

# 7. Run all automated unit and Streamlit UI tests
pytest -v
```
