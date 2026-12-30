# Bus Fleet Maintenance Predictor with Maintenance Calendar Export

**Academic Machine Learning Case Study Report (B.Tech Second-Year Submission)**

> **Important Decision-Support Warning:**  
> *Machine Learning predictions are decision-support recommendations. A qualified mechanic must inspect and confirm every maintenance job.*

---

## 1. Abstract

Public and institutional bus fleets rely on timely preventive maintenance to avoid unexpected breakdowns, service delays, and passenger safety hazards. Traditional maintenance relies either on fixed mileage schedules (which can over-service healthy vehicles or miss buses experiencing frequent faults) or reactive repairs after a breakdown occurs.

This project presents **Bus Fleet Maintenance Predictor with Maintenance Calendar Export**, an end-to-end Python and Scikit-Learn Machine Learning application that predicts weekly bus maintenance requirements (`service_needed`: `0` = No service required, `1` = Service required) from operational features: `kilometres_since_service`, `breakdowns_last_3_months`, `vehicle_age_years`, and `tyre_wear_percentage`. A reproducible synthetic dataset of **600 bus-week records** (`30` buses × `20` weeks) was generated and analyzed through Exploratory Data Analysis (EDA). Two Scikit-Learn classification pipelines—**LogisticRegression** (linear baseline) and **MLPClassifier** (Multi-Layer Perceptron neural network)—were trained using an 80:20 stratified split and `StandardScaler` inside an `sklearn.pipeline.Pipeline` to prevent data leakage.

On the 120-record test set (`random_state=42`), **MLPClassifier** achieved higher **Recall (`0.5581` vs. `0.5116`)** and higher **F1-Score (`0.5783` vs. `0.5641`)**, reducing missed maintenance cases (False Negatives) from `21` to `19`, while **LogisticRegression** achieved `0.7167` Accuracy and `0.6286` Precision. Both trained pipelines are persisted with **Joblib**, served through an interactive **Streamlit** dashboard supporting custom fleet CSV uploads, and connected to a reproducible **7-day maintenance calendar exporter** (`outputs/maintenance_calendar.csv` and `.ics` download). An independent **8-bus validation table** achieved `7/8` (`87.5%`) agreement, and all `23` automated unit and UI tests passed.

---

## 2. Introduction

Managing a bus fleet involves balancing vehicle availability, workshop capacity, maintenance costs, and passenger safety. Every week, fleet managers must decide which buses should enter the service bay and which can safely stay on the road. Machine Learning offers a data-driven way to combine multiple wear indicators—distance driven, recent mechanical failures, age, and tyre condition—into a consistent risk score.

This project was designed with clean, beginner-friendly software engineering practices suitable for academic study and viva explanation:
- Separation of concerns across `src/` (data generation, EDA, preprocessing, training, inference, visualizations, calendar export, validation) and `app/` (Streamlit web UI).
- Reproducible randomness (`RANDOM_STATE = 42`).
- Strict data-leakage prevention (`service_needed`, `bus_id`, and `week` excluded from model input features; `StandardScaler` fitted strictly on training folds).
- Practical workshop integration via a 7-day maintenance schedule export.

---

## 3. Problem Statement

Fleet operators often lack an automated, quantitative way to prioritize which buses need immediate workshop inspection when multiple risk factors interact simultaneously (for instance, an older bus with several recent breakdowns even at moderate mileage). Missing a bus that actually needs servicing (a **False Negative**) leads to roadside breakdowns, safety hazards, and costly emergency repairs. Furthermore, raw risk predictions alone are not actionable unless translated into a balanced weekly workshop schedule.

---

## 4. Objectives

1. **Generate a Realistic Reproducible Dataset:** Build a synthetic dataset of `600` bus-week records (`data/bus_fleet.csv`) with realistic wear patterns, post-service odometer resets, and probabilistic noise.
2. **Perform Exploratory Data Analysis & Preprocessing:** Inspect distributions, missing values, duplicates, and feature-target correlations using Pandas, NumPy, and Matplotlib, and prepare clean `X` and `y`.
3. **Train & Compare Two ML Models:** Implement `MLPClassifier` and `LogisticRegression` using Scikit-Learn `Pipeline`s with `StandardScaler` on an 80:20 stratified split.
4. **Prioritize Recall for Safety:** Evaluate Accuracy, Precision, Recall, F1-Score, and Confusion Matrices, emphasizing Recall to minimize missed maintenance jobs.
5. **Deploy an Interactive Streamlit Dashboard:** Allow users to view fleet KPIs, upload custom fleet CSVs with validation, inspect predictions and charts, and download 7-day maintenance schedules (`CSV` and `.ics`).
6. **Validate & Test Thoroughly:** Verify behavior using an independent 8-bus case-study table (`outputs/test_results.csv`) and automated `pytest` + Streamlit `AppTest` checks.

---

## 5. Existing System

In conventional small-to-medium transit depots:
- **Static Interval Servicing:** Buses are serviced strictly every fixed number of kilometres (e.g., every 10,000 km), ignoring recent breakdown history or bus age.
- **Manual Spreadsheet Tracking:** Maintenance logs live in disconnected spreadsheets, making it hard to spot multi-factor risk patterns across dozens of vehicles.
- **Reactive Repairs:** Buses with frequent minor faults are sometimes kept running until a breakdown occurs on route.
- **Ad-hoc Scheduling:** Workshop bays are assigned manually without balancing workload across the week.

---

## 6. Proposed System

The proposed **Bus Fleet Maintenance Predictor with Maintenance Calendar Export** improves on manual workflows by:
- Combining four measurable indicators (`kilometres_since_service`, `breakdowns_last_3_months`, `vehicle_age_years`, `tyre_wear_percentage`) in a trained **MLPClassifier** pipeline.
- Ranking buses by predicted maintenance probability (`0%–100%`) and risk tier (`High`, `Medium`, `Low`).
- Providing a **Streamlit web interface** with instant KPIs, visual charts, and validated CSV uploads.
- Automatically distributing buses predicted as `Service Required` across a **7-day preventive workshop schedule** (`outputs/maintenance_calendar.csv` and `.ics` export) while keeping a clear mechanic confirmation safeguard.

---

## 7. Functional Requirements

1. **Dataset Generation:** Generate `600` bus-week records (`30` buses × `20` weeks) with fixed seed `42` and save to `data/bus_fleet.csv`.
2. **EDA & Preprocessing:** Load CSV, check shape, missing values, duplicates, descriptive stats, correlations, save 4 EDA charts (`outputs/charts/`), and prepare `X` (4 features) and `y` (`service_needed`).
3. **Model Training & Persistence:** Train `LogisticRegression` and `MLPClassifier` inside `Pipeline(StandardScaler + Classifier)`, save `.joblib` artifacts to `models/`, and save comparison metrics to `outputs/model_comparison.csv`.
4. **CSV Upload & Validation:** Accept custom CSV uploads via `st.file_uploader`, check required columns and numeric types, impute missing numeric values cleanly, and display clear error messages for invalid files.
5. **Prediction & Visualization:** Display `Total Buses`, `Buses Requiring Service`, `Buses Not Requiring Service`, `Maintenance Risk %`, bus-level prediction tables, and Matplotlib charts.
6. **7-Day Calendar Export:** Schedule `Service Required` buses across the next 7 days reproducibly, export to `outputs/maintenance_calendar.csv`, provide `st.download_button` for `.csv` and `.ics`, and handle 0-bus cases cleanly.
7. **8-Bus Validation:** Run 8 independent test records through the saved MLP model and save results to `outputs/test_results.csv`.

---

## 8. Non-Functional Requirements

- **Reproducibility:** Fixed `RANDOM_STATE = 42` for dataset generation, train/test splitting, model training, and deterministic 7-day scheduling.
- **Data Leakage Prevention:** `StandardScaler` is encapsulated inside `sklearn.pipeline.Pipeline` so test statistics never leak into training; `bus_id`, `week`, and `service_needed` are excluded from `X`.
- **Usability:** Clean Streamlit sidebar navigation, readable tables, plain-English error messages, and beginner-friendly code comments.
- **Maintainability:** Modular separation across `src/`, `app/`, `tests/`, and centralized paths in `src/config.py`.
- **Safety Compliance:** Mandatory mechanic inspection warning displayed prominently in the UI and documentation.

---

## 9. System Architecture

```mermaid
flowchart LR
    A["Synthetic Data Generator\n(src/data_generator.py)"] --> B["data/bus_fleet.csv\n(600 rows, 7 cols)"]
    B --> C["EDA & Preprocessing\n(src/eda.py, src/data_preprocessing.py)"]
    C --> D["Model Training\n(src/train_model.py)"]
    D --> E["Saved Joblib Pipelines\nmodels/mlp_pipeline.joblib\nmodels/logistic_regression_pipeline.joblib"]
    E --> F["Inference & Validation\n(src/predict.py)"]
    U["User Uploaded CSV\n(st.file_uploader)"] --> F
    F --> G["Streamlit Dashboard\n(app/streamlit_app.py)"]
    F --> H["7-Day Calendar Exporter\n(src/calendar_exporter.py)"]
    H --> I["outputs/maintenance_calendar.csv\n& .ics Download"]
    E --> J["8-Bus Validation Suite\n(src/validation_suite.py)"]
    J --> K["outputs/test_results.csv"]
```

---

## 10. Dataset Description

The dataset ([data/bus_fleet.csv](data/bus_fleet.csv)) contains **600 bus-week records** simulating **30 buses (`BUS-001` to `BUS-030`) over 20 consecutive weeks** (`7` columns, `0` missing values, `0` duplicate rows). After a bus receives service (`service_needed = 1`), its `kilometres_since_service` resets in the following week (and heavily worn tyres are replaced), mirroring real fleet operations.

| Column Name | Data Type | Role | Description & Observed Range |
| --- | --- | --- | --- |
| `bus_id` | `str` | Identifier (Excluded from `X`) | Unique bus code (`BUS-001` to `BUS-030`). |
| `week` | `int64` | Time Index (Excluded from `X`) | Simulation week (`1` to `20`). |
| `kilometres_since_service` | `int64` | Input Feature | Distance driven since last maintenance (`500`–`12,964` km; mean `3,182.32`). |
| `breakdowns_last_3_months` | `int64` | Input Feature | Breakdown count in the last 3 months (`0`–`5`; mean `1.20`). |
| `vehicle_age_years` | `int64` | Input Feature | Bus age in years (`1`–`14`; mean `7.03`). |
| `tyre_wear_percentage` | `float64` | Input Feature | Tyre tread wear percentage (`8.6%`–`83.4%`; mean `41.64%`). |
| `service_needed` | `int64` | Target Label (Excluded from `X`) | Binary target: `0` = No service (`385` rows, `64.17%`), `1` = Service required (`215` rows, `35.83%`). |

### Exploratory Data Analysis Findings
- **Strongest positive predictors:** `breakdowns_last_3_months` (`r = +0.4494`), `vehicle_age_years` (`r = +0.3289`), and `tyre_wear_percentage` (`r = +0.1344`).
- **Grouped means (`service_needed = 0` vs. `1`):** Average breakdowns increase from `0.79` to `1.94`, average vehicle age increases from `5.92` to `9.03` years, and average tyre wear increases from `39.86%` to `44.84%`.
- **Interesting mileage observation:** `kilometres_since_service` shows a near-zero linear correlation (`r = -0.0138`) because breakdown-prone and older buses trigger servicing early and reset their odometers before accumulating extreme mileage, whereas healthy buses run longer between services.

---

## 11. Data Preprocessing

Implemented in [src/data_preprocessing.py](src/data_preprocessing.py) and [src/eda.py](src/eda.py):

1. **Missing Value Handling (`handle_missing_values`):** Drops any rows missing critical identifiers (`bus_id`, `week`) or target (`service_needed`) during training, and imputes missing numeric feature values using column medians.
2. **Duplicate Removal (`remove_duplicates`):** Removes exact duplicate rows and duplicate `(bus_id, week)` pairs (`0` found in `data/bus_fleet.csv`).
3. **Feature / Target Separation (`split_features_and_target`):**
   - **Included in `X` (4 features):** `kilometres_since_service`, `breakdowns_last_3_months`, `vehicle_age_years`, `tyre_wear_percentage`.
   - **Excluded from `X`:** `bus_id` (identifier—prevents memorizing specific buses), `week` (calendar index), and `service_needed` (target—prevents target leakage).
4. **Feature Scaling (`StandardScaler`):** Standardizes each feature using $x_{\text{scaled}} = \frac{x - \mu}{\sigma}$ so that large-magnitude features like `kilometres_since_service` (`500–12,964`) do not dominate small-magnitude features like `breakdowns_last_3_months` (`0–5`). During training, `StandardScaler` is placed inside `sklearn.pipeline.Pipeline` so $\mu$ and $\sigma$ are learned only from the `480` training rows.

---

## 12. Machine Learning Algorithms

Both models were trained on an **80:20 stratified split** (`480` training records, `120` test records, `random_state=42`).

### 12.1 LogisticRegression (Baseline Linear Model)
- **How it works mathematically:** Computes a weighted linear combination of the 4 standardized features $z = w_1 x_1 + w_2 x_2 + w_3 x_3 + w_4 x_4 + b$ and passes it through the **sigmoid function**:
  $$\hat{p} = \frac{1}{1 + e^{-z}}$$
  If $\hat{p} \ge 0.5$, the model predicts `1` (`Service Required`); otherwise `0`. Weights are learned by minimizing binary cross-entropy (log-loss).
- **Practical role:** Fast, interpretable linear baseline (`max_iter=1000`, `random_state=42`). It assumes a single straight hyperplane separates healthy and service-due buses.

### 12.2 MLPClassifier (Multi-Layer Perceptron Neural Network)
- **How it works mathematically:** An artificial neural network organized into layers:
  1. **Input Layer:** Accepts the 4 standardized features.
  2. **Two Hidden Layers (`16` neurons → `8` neurons):** Each neuron computes a weighted sum and applies the non-linear **ReLU** activation ($\text{ReLU}(z) = \max(0, z)$), enabling the model to learn curved boundaries and feature interactions (such as older age combined with tyre wear).
  3. **Output Layer:** Applies a logistic mapping to produce the maintenance risk probability $\hat{p} \in [0, 1]$.
  4. **Optimization:** Uses the **Adam** optimizer (`alpha=0.05` L2 regularization, `max_iter=2000`, `tol=1e-4`, `random_state=42`) to update weights via backpropagation without overfitting the 480-row training set.
- **Practical role:** Captures non-linear risk patterns better than a linear boundary, helping catch more buses that require service.

---

## 13. Model Comparison

Observed evaluation results on the `120`-record stratified test split (`outputs/model_comparison.csv`):

| Model | Accuracy | Precision | **Recall (Primary)** | F1-Score | False Negatives (Missed Maintenance) | False Positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LogisticRegression** | **0.7167** | **0.6286** | 0.5116 | 0.5641 | 21 | **13** |
| **MLPClassifier** | 0.7083 | 0.6000 | **0.5581** | **0.5783** | **19** | 16 |

### Confusion Matrices (`rows = Actual [0, 1]`, `cols = Predicted [0, 1]`)
- **LogisticRegression:** `TN = 64`, `FP = 13`, `FN = 21`, `TP = 22`
- **MLPClassifier:** `TN = 61`, `FP = 16`, `FN = 19`, `TP = 24`

### Why Recall Is Prioritized
In bus fleet maintenance, a **False Negative (`FN`)** means predicting *"No Service Required"* for a bus that actually needs servicing. Missing such a bus risks on-road breakdowns, passenger safety incidents, and expensive emergency repairs. **MLPClassifier** achieves higher **Recall (`0.5581` vs. `0.5116`)** and higher **F1-Score (`0.5783` vs. `0.5641`)**, reducing missed maintenance cases from `21` to `19`, which makes it the preferred model for deployment in [app/streamlit_app.py](app/streamlit_app.py).

---

## 14. Streamlit Implementation

The web dashboard ([app/streamlit_app.py](app/streamlit_app.py)) provides four sidebar-navigated pages:

1. **Dashboard & Predictions:**
   - Displays 4 KPI metric cards (`Total Buses`, `Buses Requiring Service`, `Buses Not Requiring Service`, `Maintenance Risk %`).
   - Supports switching between **Latest Snapshot per Bus (`30` buses)** and **All Bus-Week Records (`600` records)** when multi-week history is loaded.
   - Loads `models/mlp_pipeline.joblib` via Joblib (`@st.cache_resource`) and displays predictions in an interactive `st.dataframe` with status filtering (`All Buses`, `Service Required`, `No Service Required`).
2. **Fleet CSV Upload (`st.file_uploader`):**
   - Allows uploading any custom fleet CSV, offers a downloadable sample CSV template, validates required columns (`bus_id` + 4 features) and numeric types, imputes missing numeric values if needed, and displays clear error messages for invalid/empty/corrupt uploads.
3. **Visualisations:** Renders Matplotlib charts for predicted maintenance distribution, bus-wise risk probabilities, and feature comparisons by predicted status.
4. **Model Information:** Displays the `MLPClassifier` vs. `LogisticRegression` comparison table, highlights Recall, and renders [outputs/charts/05_model_comparison.png](outputs/charts/05_model_comparison.png).
5. **Calendar Export:** Generates the 7-day maintenance schedule and provides `st.download_button` downloads for `.csv` and `.ics`.
6. **Mandatory Mechanic Confirmation Warning:** Prominently displayed at the top of the app:
   > *"Machine Learning predictions are decision-support recommendations. A qualified mechanic must inspect and confirm every maintenance job."*

---

## 15. Calendar Export

Implemented in [src/calendar_exporter.py](src/calendar_exporter.py):

1. **Filter Service-Needed Buses:** Selects only buses predicted as `Service Required` (`predicted_service_needed == 1`) by the MLP model.
2. **Priority Assignment:** Assigns `High`, `Medium`, or `Standard` priority deterministically from risk probability, breakdown count, and mileage since service.
3. **Reproducible Sorting & 7-Day Balanced Distribution:**
   - Sorts service-due buses deterministically by `(-maintenance_probability_pct, -breakdowns_last_3_months, -kilometres_since_service, bus_id)`.
   - Distributes jobs across the next 7 days (`start_date` to `start_date + 6 days`) using balanced integer division (`divmod(N, 7)`), placing higher-priority buses on earlier days while spreading daily workshop load evenly.
4. **Zero-Service Edge Case:** If 0 buses require service, returns an empty structured DataFrame (`CALENDAR_COLUMNS`), exports a valid header-only CSV, and displays a confirmation message in Streamlit without errors.
5. **Important Note:** Suggested maintenance dates are **preventive workshop scheduling recommendations**, not exact mechanical failure dates.

### Observed 7-Day Schedule (`outputs/maintenance_calendar.csv` — 30-Bus Latest Snapshot)

Running `python -m src.calendar_exporter` scheduled **12** service-due buses across all 7 days (`2026-12-18` through `2026-12-24`: `2, 2, 2, 2, 2, 1, 1` jobs/day), including `bus_id`, `predicted_service_status`, `suggested_maintenance_date`, `kilometres_since_service`, `breakdowns_last_3_months`, `maintenance_priority`, and `maintenance_probability_pct`.

---

## 16. Testing and Results

### 16.1 Eight-Bus Case Study Validation Table (`outputs/test_results.csv`)

Implemented in [src/validation_suite.py](src/validation_suite.py). Eight independent test buses were defined with domain-expected labels and passed unmodified through `models/mlp_pipeline.joblib`:

| Bus ID | Km Since Service | Breakdowns (3m) | Age (yrs) | Tyre Wear (%) | Expected Output | Predicted Output | Risk Prob (%) | Pass/Fail |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| `TEST-BUS-01` | 1,200 | 0 | 2 | 18.0 | No Service Required | No Service Required | 2.4 | **Pass** |
| `TEST-BUS-02` | 4,200 | 0 | 4 | 35.0 | No Service Required | No Service Required | 6.8 | **Pass** |
| `TEST-BUS-03` | 3,200 | 4 | 11 | 72.0 | Service Required | Service Required | 96.1 | **Pass** |
| `TEST-BUS-04` | 11,500 | 2 | 9 | 82.0 | Service Required | Service Required | 85.0 | **Pass** |
| `TEST-BUS-05` | 9,200 | 0 | 3 | 55.0 | Service Required | No Service Required | 39.4 | **Fail** |
| `TEST-BUS-06` | 1,500 | 1 | 12 | 48.0 | No Service Required | No Service Required | 31.9 | **Pass** |
| `TEST-BUS-07` | 5,400 | 3 | 8 | 68.5 | Service Required | Service Required | 89.9 | **Pass** |
| `TEST-BUS-08` | 900 | 0 | 6 | 26.0 | No Service Required | No Service Required | 6.0 | **Pass** |

- **Result:** **7/8 matched (`87.5%`)**, **1 differed (`TEST-BUS-05`)**.
- **Interpretation:** `TEST-BUS-03`, `TEST-BUS-04`, and `TEST-BUS-07` were accurately flagged as `Service Required`. `TEST-BUS-05` (high mileage `9,200 km`, `0` breakdowns, young `3`-year-old bus) was predicted as `No Service Required` (`39.4%` probability). Because ML models learn statistical patterns from noisy data rather than rigid rules, predictions are not guaranteed to match every human expectation on borderline cases—reinforcing why mechanic confirmation is essential.

### 16.2 Automated Software & Edge-Case Tests (`pytest -v`)

All **23 tests passed in 12.52s** across 7 test modules:
- Dataset shape, reproducibility, ranges, and NaN cleaning (`tests/test_data_generator.py`)
- Duplicate/missing-value handling, target/ID exclusion from `X`, standardization, and EDA charts (`tests/test_preprocessing.py`)
- Stratified pipeline training, reproducibility, and Joblib save/load (`tests/test_model.py`)
- CSV schema validation and inference (`tests/test_predict.py`)
- 7-day calendar scheduling, CSV/`.ics` export, and zero-service handling (`tests/test_calendar_exporter.py`)
- End-to-end Streamlit `AppTest` navigation, custom CSV upload, and download buttons (`tests/test_streamlit_app.py`)
- Corrupt/empty/missing-column CSV uploads, missing values, missing `.joblib` model file error handling, and 8-bus validation (`tests/test_validation_and_edge_cases.py`)

### 16.3 Generated Output Graphs

#### Target Variable Distribution
![Service Needed Distribution](outputs/charts/01_service_needed_distribution.png)

#### Input Feature Distributions
![Feature Distributions](outputs/charts/02_feature_distributions.png)

#### Feature Relationships with `service_needed`
![Features vs Target](outputs/charts/03_features_vs_service_needed.png)

#### Feature & Target Correlation Matrix
![Correlation Heatmap](outputs/charts/04_correlation_heatmap.png)

#### Model Comparison & Confusion Matrices (`LogisticRegression` vs. `MLPClassifier`)
![Model Comparison](outputs/charts/05_model_comparison.png)

### 16.4 Application Screenshots (Capture Guide for Final Printout)

> **Note:** Live browser screenshots were not automatically captured during generation because Chrome remote debugging (`DevToolsActivePort`) was not enabled in the local environment. After launching `streamlit run app/streamlit_app.py`, capture screenshots on macOS with `Cmd + Shift + 4` and save them under `outputs/screenshots/` to embed here:

- **Dashboard & Predictions View:** `outputs/screenshots/01_dashboard_predictions.png` *(4 KPI cards, mechanic warning banner, and MLP prediction table)*
- **Fleet CSV Upload & Filter View:** `outputs/screenshots/02_csv_upload.png` *(sidebar file uploader and filtered bus predictions)*
- **Visualisations View:** `outputs/screenshots/03_visualisations.png` *(maintenance distribution, bus-wise predictions, and feature analysis)*
- **Model Information View:** `outputs/screenshots/04_model_info.png` *(Recall comparison and confusion matrices)*
- **7-Day Calendar Export View:** `outputs/screenshots/05_calendar_export.png` *(7-day schedule table and CSV/`.ics` download buttons)*

---

## 17. Limitations

1. **Synthetic Dataset:** The `600` records are simulated rather than real depot telemetry, so real-world sensor noise and seasonal weather patterns are simplified.
2. **Moderate Recall (`0.5581`):** Due to realistic stochastic noise in the maintenance risk generator and limited feature count (`4` features), borderline cases can still produce False Negatives or False Positives.
3. **Static Weekly Snapshot:** Predictions treat each row independently without modeling multi-week sequence trends (e.g., sudden week-over-week jump in breakdowns).
4. **No Workshop Resource Details:** The 7-day calendar balances bus counts per day without modeling mechanic shift schedules or spare-parts inventory.

---

## 18. Future Scope

1. **Real Telematics Integration:** Connect to live OBD-II / GPS fleet telemetry (engine temperature, brake pad thickness, battery voltage, oil pressure).
2. **Threshold Tuning & Class Weighting:** Tune the classification probability threshold (e.g., lowering from `0.50` to `0.40`) or apply `class_weight="balanced"` / ensemble models (Random Forest, Gradient Boosting) to push Recall higher.
3. **Component-Level Predictions:** Predict *which* subsystem needs maintenance (brakes, engine, tyres, transmission) instead of a single binary flag.
4. **Live Calendar Sync:** Integrate Google Calendar / Microsoft Graph APIs for automatic workshop notifications.

---

## 19. Conclusion

The **Bus Fleet Maintenance Predictor with Maintenance Calendar Export** successfully demonstrates an end-to-end Machine Learning workflow—from reproducible dataset generation, EDA, and leakage-free preprocessing to comparative model training (`MLPClassifier` vs. `LogisticRegression`), Joblib persistence, Streamlit deployment, 7-day calendar generation, and systematic validation. By prioritizing **Recall**, separating model inputs cleanly from identifiers/targets, and enforcing a mechanic confirmation safeguard, the project provides a practical, well-tested decision-support tool for fleet maintenance planning.

---

## 20. Setup & Execution Commands (macOS)

```bash
# 1. Navigate to project directory and set up virtual environment
cd /Users/himanshukatiyara/ML
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# 2. Run the full ML pipeline
python -m src.data_generator
python -m src.eda
python -m src.train_model
python -m src.calendar_exporter
python -m src.validation_suite

# 3. Launch the Streamlit application
streamlit run app/streamlit_app.py

# 4. Run automated test suite
pytest -v
```

---

## 21. References

1. Pedregosa et al., *"Scikit-learn: Machine Learning in Python"*, Journal of Machine Learning Research (JMLR), 2011. — https://scikit-learn.org/stable/
2. McKinney, W., *"Data Structures for Statistical Computing in Python (Pandas)"*, Proceedings of the 9th Python in Science Conference, 2010. — https://pandas.pydata.org/
3. Harris et al., *"Array programming with NumPy"*, Nature, 2020. — https://numpy.org/
4. Hunter, J. D., *"Matplotlib: A 2D Graphics Environment"*, Computing in Science & Engineering, 2007. — https://matplotlib.org/
5. Streamlit Documentation — https://docs.streamlit.io/
6. Joblib Documentation — https://joblib.readthedocs.io/
7. RFC 5545: *Internet Calendaring and Scheduling Core Object Specification (iCalendar)* — https://datatracker.ietf.org/doc/html/rfc5545
