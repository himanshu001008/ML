"""Model training, evaluation, comparison, and Joblib persistence module.

Compares two Scikit-Learn classification pipelines on `data/bus_fleet.csv`:
1. LogisticRegression (baseline linear model)
2. MLPClassifier (Multi-Layer Perceptron neural network)

Key engineering safeguards:
- Uses `split_features_and_target` so `service_needed` (and IDs `bus_id`, `week`)
  are never included in `X`.
- Performs a stratified 80:20 train/test split with fixed `RANDOM_STATE`.
- Wraps `StandardScaler` inside an `sklearn.pipeline.Pipeline` so scaling
  statistics are computed strictly from the training fold (no data leakage).
- Evaluates Accuracy, Precision, Recall (highlighted due to maintenance safety
  risk), F1-score, and Confusion Matrix.
- Saves both trained pipelines to `models/` using Joblib.
"""

from pathlib import Path
from typing import Any, Dict, Tuple
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    BUS_FLEET_DATA_PATH,
    CHARTS_DIR,
    LOGREG_MODEL_PATH,
    MLP_MODEL_PATH,
    MODEL_COMPARISON_PATH,
    RANDOM_STATE,
)
from src.data_preprocessing import load_fleet_data, split_features_and_target
from src.visualizations import plot_model_comparison


def build_pipelines(random_state: int = RANDOM_STATE) -> Dict[str, Pipeline]:
    """Create unfitted Scikit-Learn Pipelines with StandardScaler + classifier."""
    logreg_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )

    mlp_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(16, 8),
                    activation="relu",
                    solver="adam",
                    alpha=0.05,
                    max_iter=2000,
                    tol=1e-4,
                    random_state=random_state,
                ),
            ),
        ]
    )

    return {
        "LogisticRegression": logreg_pipeline,
        "MLPClassifier": mlp_pipeline,
    }


def evaluate_classifier(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """Generate test predictions and compute classification metrics."""
    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": cm,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "y_pred": y_pred,
    }


def train_and_evaluate(
    data_path: Path = BUS_FLEET_DATA_PATH,
    mlp_model_path: Path = MLP_MODEL_PATH,
    logreg_model_path: Path = LOGREG_MODEL_PATH,
    comparison_csv_path: Path = MODEL_COMPARISON_PATH,
    chart_path: Path = CHARTS_DIR / "05_model_comparison.png",
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline], Dict[str, Dict[str, Any]]]:
    """Run stratified 80:20 split, train both pipelines, evaluate, and save artifacts."""
    df = load_fleet_data(data_path)
    X, y = split_features_and_target(df)

    # Defensive check: confirm target is never inside X
    assert "service_needed" not in X.columns

    # 80:20 stratified split with fixed random_state
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=random_state,
    )

    pipelines = build_pipelines(random_state=random_state)
    model_paths = {
        "LogisticRegression": logreg_model_path,
        "MLPClassifier": mlp_model_path,
    }

    metrics_by_model: Dict[str, Dict[str, Any]] = {}
    comparison_rows = []

    for model_name, pipeline in pipelines.items():
        # Fit scaling + classifier strictly on training set to prevent data leakage
        pipeline.fit(X_train, y_train)

        # Evaluate on unseen test set
        metrics = evaluate_classifier(pipeline, X_test, y_test)
        metrics_by_model[model_name] = metrics

        # Save fitted pipeline via Joblib
        out_path = model_paths[model_name]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, out_path)

        comparison_rows.append(
            {
                "Model": model_name,
                "Accuracy": round(metrics["accuracy"], 4),
                "Precision": round(metrics["precision"], 4),
                "Recall": round(metrics["recall"], 4),
                "F1-Score": round(metrics["f1_score"], 4),
                "False Negatives (Missed Maintenance)": metrics["fn"],
                "False Positives": metrics["fp"],
            }
        )

    results_df = pd.DataFrame(comparison_rows)

    comparison_csv_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(comparison_csv_path, index=False)
    fig = plot_model_comparison(results_df, metrics_by_model, save_path=chart_path)
    plt.close(fig)

    return results_df, pipelines, metrics_by_model


def print_training_report(
    results_df: pd.DataFrame,
    metrics_by_model: Dict[str, Dict[str, Any]],
) -> None:
    """Print clear model comparison table, confusion matrices, and recall summary."""
    print("=== Model Comparison Results (80:20 Stratified Split, random_state=42) ===")
    print(results_df.to_string(index=False))

    for model_name, metrics in metrics_by_model.items():
        cm = metrics["confusion_matrix"]
        print(f"\n--- {model_name} Confusion Matrix (rows=Actual [0,1], cols=Pred [0,1]) ---")
        print(cm)
        print(
            f"TN={metrics['tn']}, FP={metrics['fp']}, "
            f"FN={metrics['fn']} (missed maintenance!), TP={metrics['tp']}"
        )

    best_recall_row = results_df.sort_values(by=["Recall", "F1-Score"], ascending=False).iloc[0]
    print("\n=== Recall Risk Analysis ===")
    print(
        f"Highest Recall model: {best_recall_row['Model']} "
        f"(Recall = {best_recall_row['Recall']:.4f}, "
        f"Missed Maintenance Cases / FN = {best_recall_row['False Negatives (Missed Maintenance)']})"
    )
    print(
        "Why Recall Matters: A False Negative predicts 'No Service Needed' when a bus "
        "actually requires maintenance, risking breakdowns, passenger safety issues, and costly repairs."
    )


def train_and_save_model() -> None:
    """Train both maintenance prediction pipelines and save them with Joblib."""
    results_df, _, metrics_by_model = train_and_evaluate()
    print_training_report(results_df, metrics_by_model)
    print(f"\nSaved LogisticRegression pipeline: {LOGREG_MODEL_PATH}")
    print(f"Saved MLPClassifier pipeline:      {MLP_MODEL_PATH}")
    print(f"Saved comparison table CSV:        {MODEL_COMPARISON_PATH}")
    print(f"Saved comparison chart:            {CHARTS_DIR / '05_model_comparison.png'}")


if __name__ == "__main__":
    train_and_save_model()
