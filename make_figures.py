#!/usr/bin/env python3
"""Create the maps and model comparison figures used in the report."""

import argparse
import json
import re
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

from prepare_data import ARTIFACTS_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PREPARED_DATA_DIR = ARTIFACTS_DIR / "data"
TABLE_DIR = ARTIFACTS_DIR / "tables"
FIGURE_DIR = ARTIFACTS_DIR / "figures"

COLORS = {
    "navy": "#16324F",
    "blue": "#2E86AB",
    "orange": "#F18F01",
    "red": "#C73E1D",
}

FEATURE_LABELS = {
    "no_vehicle_available_pct": "No vehicle available",
    "poverty_rate_pct": "Poverty rate",
    "unemployment_rate_pct": "Unemployment rate",
    "log_total_population": "Log total population",
}


def prediction_column_name(model_name: str) -> str:
    short_name = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    return f"pred_{short_name}"


def _finish_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()


# 1. Maps of the outcome variable
def save_arrest_count_map(tracts: gpd.GeoDataFrame, path: Path) -> None:
    frame = tracts.copy()
    frame["log_arrest_count"] = np.log1p(frame["arrest_count"])
    fig, ax = plt.subplots(figsize=(9, 9))
    frame.plot(
        column="log_arrest_count",
        cmap="YlOrRd",
        linewidth=0.05,
        edgecolor="white",
        legend=True,
        ax=ax,
        legend_kwds={"label": "log(1 + 2025 arrest count)", "shrink": 0.65},
    )
    ax.set_title("2025 NYPD Arrest Counts by Census Tract", fontsize=16, pad=12)
    ax.set_axis_off()
    fig.text(
        0.5,
        0.04,
        "Source: NYC Open Data; tract assignment by arrest coordinates",
        ha="center",
        fontsize=9,
    )
    _finish_figure(path)


def save_gi_map(tracts: gpd.GeoDataFrame, path: Path) -> None:
    limit = max(2.0, float(np.nanpercentile(np.abs(tracts["gi_zscore"]), 98)))
    _fig, ax = plt.subplots(figsize=(9, 9))
    tracts.plot(
        column="gi_zscore",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        linewidth=0.05,
        edgecolor="white",
        legend=True,
        ax=ax,
        legend_kwds={"label": "Local Getis-Ord Gi* z-score", "shrink": 0.65},
    )
    ax.set_title(
        "Spatial Concentration of 2025 Arrests (Local Gi*)", fontsize=16, pad=12
    )
    ax.set_axis_off()
    _finish_figure(path)


# 2. Overall model and fold-level comparisons
def save_regression_metrics(metrics: pd.DataFrame, path: Path) -> None:
    ordered = metrics.sort_values("rmse", ascending=True)
    _fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bars = ax.barh(ordered["model"], ordered["rmse"], color=COLORS["blue"])
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    ax.set_xlabel("Nested NTA-grouped outer-fold RMSE (lower is better)")
    ax.set_title("Regression Model Comparison")
    ax.grid(axis="x", alpha=0.2)
    sns.despine(ax=ax)
    _finish_figure(path)


def save_fold_rmse_plot(
    fold_metrics: pd.DataFrame, pooled_metrics: pd.DataFrame, path: Path
) -> None:
    ordered = pooled_metrics.sort_values("rmse").reset_index(drop=True)
    positions = {model: position for position, model in enumerate(ordered["model"])}
    _fig, ax = plt.subplots(figsize=(8.6, 5.2))

    fold_label_added = False
    pooled_label_added = False
    for row in ordered.itertuples(index=False):
        values = fold_metrics.loc[fold_metrics["model"].eq(row.model), "rmse"]
        y_position = positions[row.model]
        ax.scatter(
            values,
            np.full(len(values), y_position),
            s=38,
            alpha=0.78,
            color=COLORS["blue"],
            edgecolors="white",
            linewidths=0.4,
            label="Individual outer folds" if not fold_label_added else None,
            zorder=2,
        )
        fold_label_added = True
        ax.scatter(
            [row.rmse],
            [y_position],
            marker="D",
            s=64,
            color=COLORS["orange"],
            edgecolors=COLORS["navy"],
            linewidths=0.6,
            label="Pooled out-of-fold RMSE" if not pooled_label_added else None,
            zorder=3,
        )
        pooled_label_added = True

    ax.set_yticks(range(len(ordered)), ordered["model"])
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (lower is better)")
    ax.set_title("Outer-Fold RMSE Distribution by Model")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    sns.despine(ax=ax)
    _finish_figure(path)


def save_selection_frequency(
    selection_frequency: pd.DataFrame, path: Path
) -> None:
    selected = selection_frequency.loc[selection_frequency["fold_count"].gt(0)].copy()
    selected["label"] = selected["feature"].map(FEATURE_LABELS).fillna(
        selected["feature"].str.replace("_", " ").str.title()
    )
    selected = selected.sort_values(["fold_count", "label"])
    total_folds = int(selected["total_folds"].max())

    _fig, ax = plt.subplots(figsize=(7.8, 4.5))
    bars = ax.barh(selected["label"], selected["fold_count"], color=COLORS["blue"])
    labels = [f"{int(value)}/{total_folds}" for value in selected["fold_count"]]
    ax.bar_label(bars, labels=labels, padding=4, fontsize=9)
    ax.set_xlim(0, total_folds + 0.65)
    ax.set_xticks(range(total_folds + 1))
    ax.set_xlabel("Number of outer folds selected")
    ax.set_title("Forward-BIC Predictor Stability Across Outer Folds")
    ax.grid(axis="x", alpha=0.2)
    sns.despine(ax=ax)
    _finish_figure(path)


# 3. Prediction and coefficient plots
def save_residual_map(
    tracts: gpd.GeoDataFrame,
    residuals: pd.Series,
    model_name: str,
    path: Path,
) -> None:
    frame = tracts.copy()
    frame["oof_residual"] = np.asarray(residuals)
    limit = max(0.1, float(np.nanpercentile(np.abs(frame["oof_residual"]), 98)))

    fig, ax = plt.subplots(figsize=(9, 9))
    frame.plot(
        column="oof_residual",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        linewidth=0.05,
        edgecolor="white",
        legend=True,
        ax=ax,
        legend_kwds={
            "label": "Observed Gi* − predicted Gi*",
            "shrink": 0.65,
        },
    )
    ax.set_title(f"Out-of-Fold Residuals: {model_name}", fontsize=16, pad=12)
    ax.set_axis_off()
    fig.text(
        0.5,
        0.04,
        "Red = underprediction; blue = overprediction",
        ha="center",
        fontsize=9,
    )
    _finish_figure(path)


def save_prediction_scatter(
    observed: pd.Series, predicted: pd.Series, model_name: str, path: Path
) -> None:
    _fig, ax = plt.subplots(figsize=(6.5, 6.1))
    ax.scatter(
        observed,
        predicted,
        s=14,
        alpha=0.45,
        color=COLORS["navy"],
        edgecolors="none",
    )
    lower = float(min(observed.min(), predicted.min()))
    upper = float(max(observed.max(), predicted.max()))
    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        color=COLORS["orange"],
        linewidth=1.5,
    )
    ax.set_xlabel("Observed Gi* z-score")
    ax.set_ylabel("Cross-validated predicted Gi* z-score")
    ax.set_title(f"Observed vs. Predicted: {model_name}")
    ax.grid(alpha=0.18)
    sns.despine(ax=ax)
    _finish_figure(path)


def save_coefficient_heatmap(coefficients: pd.DataFrame, path: Path) -> None:
    display = coefficients.set_index("feature")
    _fig, ax = plt.subplots(figsize=(9.4, 7.0))
    limit = max(0.05, float(np.nanmax(np.abs(display.to_numpy()))))
    sns.heatmap(
        display,
        cmap="RdBu_r",
        center=0,
        vmin=-limit,
        vmax=limit,
        linewidths=0.25,
        cbar_kws={"label": "Standardized coefficient"},
        ax=ax,
    )
    ax.set_xlabel("Model")
    ax.set_ylabel("ACS predictor")
    ax.set_title("How Coefficients Change Across Regression Models")
    _finish_figure(path)


def save_coefficient_paths(paths: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.4), sharey=True)
    for ax, model_name in zip(axes, ("Ridge", "Lasso"), strict=True):
        subset = paths.loc[paths["model"].eq(model_name)]
        for feature, feature_path in subset.groupby("feature", sort=False):
            ax.plot(
                feature_path["alpha"],
                feature_path["coefficient"],
                linewidth=1.35,
                label=feature,
            )
        ax.axhline(0, color="#777777", linewidth=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("Regularization strength (alpha)")
        ax.set_title(f"{model_name} coefficient path")
        ax.grid(alpha=0.16)
        sns.despine(ax=ax)
    axes[0].set_ylabel("Standardized coefficient")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        fontsize=7.5,
        frameon=False,
    )
    fig.suptitle("Coefficient Shrinkage as Regularization Increases", fontsize=14)
    fig.subplots_adjust(bottom=0.28, top=0.86, wspace=0.08)
    _finish_figure(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create maps and model-comparison figures."
    )
    return parser.parse_args()


def main() -> None:
    parse_args()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    tract_data = gpd.read_parquet(PREPARED_DATA_DIR / "tract_data.parquet")
    model_data = gpd.read_parquet(
        PREPARED_DATA_DIR / "tract_modeling_data.parquet"
    )
    regression_metrics = pd.read_csv(TABLE_DIR / "regression_metrics.csv")
    fold_metrics = pd.read_csv(TABLE_DIR / "regression_fold_metrics.csv")
    selection_frequency = pd.read_csv(
        TABLE_DIR / "forward_bic_selection_frequency.csv"
    )
    coefficients = pd.read_csv(TABLE_DIR / "regression_coefficients.csv")
    coefficient_paths = pd.read_csv(TABLE_DIR / "coefficient_paths.csv")
    data_audit = json.loads(
        (TABLE_DIR / "data_audit.json").read_text(encoding="utf-8")
    )
    best_model = data_audit["best_regression_model"]
    best_predictions = model_data[prediction_column_name(best_model)]

    save_arrest_count_map(tract_data, FIGURE_DIR / "arrest_count_map.png")
    save_gi_map(tract_data, FIGURE_DIR / "gi_zscore_map.png")
    save_regression_metrics(
        regression_metrics, FIGURE_DIR / "regression_metrics.png"
    )
    save_fold_rmse_plot(
        fold_metrics,
        regression_metrics,
        FIGURE_DIR / "regression_fold_rmse.png",
    )
    save_prediction_scatter(
        model_data["gi_zscore"],
        best_predictions,
        best_model,
        FIGURE_DIR / "best_model_scatter.png",
    )
    save_residual_map(
        model_data,
        model_data["best_model_oof_residual"],
        best_model,
        FIGURE_DIR / "best_model_residual_map.png",
    )
    save_selection_frequency(
        selection_frequency,
        FIGURE_DIR / "forward_bic_selection_frequency.png",
    )
    save_coefficient_heatmap(
        coefficients, FIGURE_DIR / "coefficient_heatmap.png"
    )
    save_coefficient_paths(
        coefficient_paths, FIGURE_DIR / "coefficient_paths.png"
    )
    print(f"Saved 9 figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
