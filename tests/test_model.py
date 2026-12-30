"""Unit tests for MLPClassifier and LogisticRegression training pipelines."""

import joblib
import pandas as pd

from src.config import FEATURE_COLUMNS
from src.data_generator import generate_bus_fleet_dataset, save_dataset
from src.train_model import train_and_evaluate


def test_train_and_evaluate_saves_reproducible_pipelines(tmp_path) -> None:
    """Both pipelines train without leakage, compute metrics, and save via Joblib."""
    df = generate_bus_fleet_dataset(num_buses=15, num_weeks=10, seed=42)
    csv_path = save_dataset(df, tmp_path / "bus_fleet.csv")

    mlp_path = tmp_path / "mlp.joblib"
    logreg_path = tmp_path / "logreg.joblib"
    comp_csv = tmp_path / "comparison.csv"
    chart_png = tmp_path / "comparison.png"

    results_1, pipelines_1, metrics_1 = train_and_evaluate(
        data_path=csv_path,
        mlp_model_path=mlp_path,
        logreg_model_path=logreg_path,
        comparison_csv_path=comp_csv,
        chart_path=chart_png,
        random_state=42,
    )

    results_2, _, _ = train_and_evaluate(
        data_path=csv_path,
        mlp_model_path=tmp_path / "mlp2.joblib",
        logreg_model_path=tmp_path / "logreg2.joblib",
        comparison_csv_path=tmp_path / "comparison2.csv",
        chart_path=tmp_path / "comparison2.png",
        random_state=42,
    )

    # Reproducibility check
    pd.testing.assert_frame_equal(results_1, results_2)

    # Saved artifacts exist
    assert mlp_path.exists()
    assert logreg_path.exists()
    assert comp_csv.exists()
    assert chart_png.exists()

    # Check 2 models evaluated and metrics valid
    assert set(results_1["Model"]) == {"LogisticRegression", "MLPClassifier"}
    for model_name in ["LogisticRegression", "MLPClassifier"]:
        m = metrics_1[model_name]
        assert 0.0 <= m["accuracy"] <= 1.0
        assert 0.0 <= m["precision"] <= 1.0
        assert 0.0 <= m["recall"] <= 1.0
        assert 0.0 <= m["f1_score"] <= 1.0
        assert m["confusion_matrix"].shape == (2, 2)
        # 20% of 150 rows = 30 test rows
        assert int(m["confusion_matrix"].sum()) == 30

        # Pipeline structure & leakage check: strictly 4 input features
        pipe = pipelines_1[model_name]
        assert "scaler" in pipe.named_steps
        assert "classifier" in pipe.named_steps
        assert pipe.n_features_in_ == len(FEATURE_COLUMNS)

    # Reload via Joblib and predict on sample feature DataFrame
    loaded_mlp = joblib.load(mlp_path)
    sample_X = df[FEATURE_COLUMNS].head(3)
    preds = loaded_mlp.predict(sample_X)
    assert len(preds) == 3
    assert set(preds).issubset({0, 1})
