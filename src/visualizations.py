"""Matplotlib visualization helpers for EDA, fleet health, and model metrics.

Responsibilities:
- Generate clear, presentation-ready charts using Matplotlib.
- Save EDA and analysis figures to `outputs/charts/`.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

# Ensure Matplotlib has a writable cache directory in sandboxed/macOS environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, TARGET_COLUMN


def _save_or_return(fig: plt.Figure, save_path: Optional[Path]) -> plt.Figure:
    """Save figure to disk if a path is provided, then close or return it."""
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_target_distribution(
    df: pd.DataFrame, save_path: Optional[Path] = None
) -> plt.Figure:
    """Plot class counts and percentages for `service_needed` (0 vs 1)."""
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    total = len(df)
    labels = ["0: No Service Required", "1: Service Required"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    colors = ["#2b7bba", "#d95f02"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="black", linewidth=0.7)

    for bar, count in zip(bars, values):
        pct = (count / total * 100.0) if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(values) * 0.02,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Distribution of Target Variable (service_needed)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Bus-Week Records")
    ax.set_ylim(0, max(values) * 1.18 if values else 1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_feature_distributions(
    df: pd.DataFrame, save_path: Optional[Path] = None
) -> plt.Figure:
    """Plot 2x2 distributions for all 4 maintenance input features."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.ravel()

    # 1. Kilometres since service
    axes[0].hist(df["kilometres_since_service"], bins=20, color="#3b82f6", edgecolor="black", alpha=0.85)
    axes[0].set_title("Kilometres Since Last Service")
    axes[0].set_xlabel("Kilometres")
    axes[0].set_ylabel("Frequency")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # 2. Breakdowns in last 3 months (discrete count)
    bd_counts = df["breakdowns_last_3_months"].value_counts().sort_index()
    axes[1].bar(bd_counts.index.astype(str), bd_counts.values, color="#f59e0b", edgecolor="black", alpha=0.9)
    axes[1].set_title("Breakdowns in Last 3 Months")
    axes[1].set_xlabel("Number of Breakdowns")
    axes[1].set_ylabel("Number of Records")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    # 3. Vehicle age (years)
    age_counts = df["vehicle_age_years"].value_counts().sort_index()
    axes[2].bar(age_counts.index, age_counts.values, color="#10b981", edgecolor="black", alpha=0.85)
    axes[2].set_title("Vehicle Age Distribution")
    axes[2].set_xlabel("Vehicle Age (Years)")
    axes[2].set_ylabel("Number of Records")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    # 4. Tyre wear percentage
    axes[3].hist(df["tyre_wear_percentage"], bins=20, color="#8b5cf6", edgecolor="black", alpha=0.85)
    axes[3].set_title("Tyre Wear Percentage")
    axes[3].set_xlabel("Tyre Wear (%)")
    axes[3].set_ylabel("Frequency")
    axes[3].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Bus Fleet Maintenance Feature Distributions", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_or_return(fig, save_path)


def plot_features_vs_target(
    df: pd.DataFrame, save_path: Optional[Path] = None
) -> plt.Figure:
    """Visualize relationships between each input feature and `service_needed`."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.ravel()

    no_service = df[df[TARGET_COLUMN] == 0]
    yes_service = df[df[TARGET_COLUMN] == 1]

    # Boxplots for continuous/numeric spread comparisons
    boxplot_specs = [
        (axes[0], "kilometres_since_service", "Kilometres Since Service vs Service Needed", "Kilometres"),
        (axes[1], "tyre_wear_percentage", "Tyre Wear (%) vs Service Needed", "Tyre Wear (%)"),
        (axes[2], "vehicle_age_years", "Vehicle Age vs Service Needed", "Age (Years)"),
    ]

    for ax, col, title, ylabel in boxplot_specs:
        bp = ax.boxplot(
            [no_service[col].values, yes_service[col].values],
            tick_labels=["0: No Service", "1: Service"],
            patch_artist=True,
        )
        for patch, color in zip(bp["boxes"], ["#93c5fd", "#fca5a5"]):
            patch.set_facecolor(color)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Bar chart: service rate (%) by breakdown count
    bd_rate = df.groupby("breakdowns_last_3_months")[TARGET_COLUMN].mean() * 100.0
    axes[3].bar(bd_rate.index.astype(str), bd_rate.values, color="#ef4444", edgecolor="black", alpha=0.85)
    axes[3].set_title("Service Needed Rate (%) by Recent Breakdowns")
    axes[3].set_xlabel("Breakdowns in Last 3 Months")
    axes[3].set_ylabel("Service Required (%)")
    axes[3].set_ylim(0, 108)
    for idx, val in enumerate(bd_rate.values):
        axes[3].text(idx, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[3].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Feature Relationships with Target (service_needed)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_or_return(fig, save_path)


def plot_correlation_heatmap(
    df: pd.DataFrame, save_path: Optional[Path] = None
) -> plt.Figure:
    """Plot a Pearson correlation heatmap for model features and `service_needed`."""
    cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    corr_matrix = df[cols].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)

    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(cols, fontsize=9)

    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr_matrix.values[i, j]
            text_color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson Correlation")
    ax.set_title("Correlation Matrix: Maintenance Features & Target", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_prediction_distribution(
    predictions_df: pd.DataFrame, save_path: Optional[Path] = None
) -> plt.Figure:
    """Plot predicted counts and percentages of buses requiring vs not requiring service."""
    counts = predictions_df["predicted_service_needed"].value_counts()
    no_service = int(counts.get(0, 0))
    yes_service = int(counts.get(1, 0))
    total = max(no_service + yes_service, 1)

    labels = ["No Service Required", "Service Required"]
    values = [no_service, yes_service]
    colors = ["#2563eb", "#dc2626"]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor="black", linewidth=0.7)

    for bar, count in zip(bars, values):
        pct = (count / total) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(values, default=1) * 0.02,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Predicted Fleet Maintenance Distribution", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Buses / Records")
    ax.set_ylim(0, max(values, default=1) * 1.2 + 0.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_bus_wise_predictions(
    predictions_df: pd.DataFrame, save_path: Optional[Path] = None
) -> plt.Figure:
    """Plot bus-wise predicted maintenance probability (%) sorted from highest to lowest."""
    bus_summary = (
        predictions_df.groupby("bus_id", as_index=False)
        .agg(
            avg_prob=("maintenance_probability_pct", "mean"),
            any_service=("predicted_service_needed", "max"),
        )
        .sort_values(by="avg_prob", ascending=True)
    )

    # Cap display to top 35 buses if a huge file is uploaded so labels stay readable
    if len(bus_summary) > 35:
        bus_summary = bus_summary.tail(35)

    fig_height = max(4.5, min(11.0, len(bus_summary) * 0.32 + 1.5))
    fig, ax = plt.subplots(figsize=(9, fig_height))

    colors = [
        "#dc2626" if val >= 50.0 else "#2563eb"
        for val in bus_summary["avg_prob"]
    ]
    ax.barh(
        bus_summary["bus_id"].astype(str),
        bus_summary["avg_prob"],
        color=colors,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.axvline(50.0, color="#111827", linestyle="--", linewidth=1.2, label="Service Threshold (50%)")

    ax.set_xlim(0, 108)
    ax.set_xlabel("Predicted Maintenance Risk Probability (%)")
    ax.set_ylabel("Bus ID")
    ax.set_title("Bus-Wise Maintenance Risk Predictions", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_feature_analysis_by_prediction(
    predictions_df: pd.DataFrame, save_path: Optional[Path] = None
) -> plt.Figure:
    """Compare average maintenance features grouped by predicted service status."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
    axes = axes.ravel()

    feature_titles = [
        ("kilometres_since_service", "Avg Kilometres Since Service", "Kilometres"),
        ("breakdowns_last_3_months", "Avg Breakdowns (Last 3 Months)", "Breakdowns"),
        ("vehicle_age_years", "Avg Vehicle Age (Years)", "Years"),
        ("tyre_wear_percentage", "Avg Tyre Wear (%)", "Tyre Wear (%)"),
    ]

    grouped = predictions_df.groupby("predicted_service_needed")[FEATURE_COLUMNS].mean()
    statuses = ["No Service Required", "Service Required"]
    colors = ["#2563eb", "#dc2626"]

    for ax, (col, title, ylabel) in zip(axes, feature_titles):
        vals = [
            float(grouped.loc[0, col]) if 0 in grouped.index else 0.0,
            float(grouped.loc[1, col]) if 1 in grouped.index else 0.0,
        ]
        bars = ax.bar(statuses, vals, color=colors, width=0.5, edgecolor="black", linewidth=0.6)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(vals, default=1) * 0.02,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(vals, default=1) * 1.2 + 0.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Feature Analysis by Predicted Maintenance Status", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_or_return(fig, save_path)


def plot_model_comparison(
    results_df: pd.DataFrame,
    metrics_by_model: Dict[str, Dict[str, Any]],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot a comparison chart showing metrics and confusion matrices for both models."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(metric_cols))
    width = 0.35

    for idx, (_, row) in enumerate(results_df.iterrows()):
        offset = (idx - 0.5) * width
        vals = [row[col] for col in metric_cols]
        bars = axes[0].bar(
            x + offset,
            vals,
            width=width,
            label=row["Model"],
            edgecolor="black",
            linewidth=0.6,
        )
        for bar, val in zip(bars, vals):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_cols, rotation=15)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Model Metric Comparison (Recall Highlighted)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    for ax, model_name in zip(axes[1:], results_df["Model"]):
        cm = metrics_by_model[model_name]["confusion_matrix"]
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["Actual 0", "Actual 1"])
        ax.set_title(f"{model_name}\nConfusion Matrix")

        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=11,
                    fontweight="bold",
                )

    fig.tight_layout()
    return _save_or_return(fig, save_path)


