from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"navy": "#16324F", "blue": "#2E86AB", "orange": "#F18F01", "red": "#C73E1D"}


def _finish_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()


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
    fig.text(0.5, 0.04, "Source: NYC Open Data; tract assignment by arrest coordinates", ha="center", fontsize=9)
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
    ax.set_title("Spatial Concentration of 2025 Arrests (Local Gi*)", fontsize=16, pad=12)
    ax.set_axis_off()
    _finish_figure(path)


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


def save_prediction_scatter(
    observed: pd.Series, predicted: pd.Series, model_name: str, path: Path
) -> None:
    _fig, ax = plt.subplots(figsize=(6.5, 6.1))
    ax.scatter(observed, predicted, s=14, alpha=0.45, color=COLORS["navy"], edgecolors="none")
    lower = float(min(observed.min(), predicted.min()))
    upper = float(max(observed.max(), predicted.max()))
    ax.plot([lower, upper], [lower, upper], linestyle="--", color=COLORS["orange"], linewidth=1.5)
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
