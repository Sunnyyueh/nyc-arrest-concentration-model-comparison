#!/usr/bin/env python3
"""Create maps and model-comparison figures from saved analysis results."""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

from nyc_arrest_project.config import load_config
from nyc_arrest_project.reporting import prediction_column_name
from nyc_arrest_project.visualization import (
    save_arrest_count_map,
    save_coefficient_heatmap,
    save_coefficient_paths,
    save_fold_rmse_plot,
    save_gi_map,
    save_prediction_scatter,
    save_regression_metrics,
    save_residual_map,
    save_selection_frequency,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create figures for the NYC arrest model comparison."
    )
    parser.add_argument("--config", type=Path, default=Path("config/project.yaml"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    artifact_dir = config.paths.artifacts
    data_dir = artifact_dir / "data"
    table_dir = artifact_dir / "tables"
    figure_dir = artifact_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    tract_data = gpd.read_parquet(data_dir / "tract_data.parquet")
    model_data = gpd.read_parquet(data_dir / "tract_modeling_data.parquet")
    regression_metrics = pd.read_csv(table_dir / "regression_metrics.csv")
    fold_metrics = pd.read_csv(table_dir / "regression_fold_metrics.csv")
    selection_frequency = pd.read_csv(
        table_dir / "forward_bic_selection_frequency.csv"
    )
    coefficients = pd.read_csv(table_dir / "regression_coefficients.csv")
    coefficient_paths = pd.read_csv(table_dir / "coefficient_paths.csv")
    data_audit = json.loads(
        (table_dir / "data_audit.json").read_text(encoding="utf-8")
    )
    best_model = data_audit["best_regression_model"]
    best_predictions = model_data[prediction_column_name(best_model)]

    save_arrest_count_map(tract_data, figure_dir / "arrest_count_map.png")
    save_gi_map(tract_data, figure_dir / "gi_zscore_map.png")
    save_regression_metrics(
        regression_metrics, figure_dir / "regression_metrics.png"
    )
    save_fold_rmse_plot(
        fold_metrics,
        regression_metrics,
        figure_dir / "regression_fold_rmse.png",
    )
    save_prediction_scatter(
        model_data["gi_zscore"],
        best_predictions,
        best_model,
        figure_dir / "best_model_scatter.png",
    )
    save_residual_map(
        model_data,
        model_data["best_model_oof_residual"],
        best_model,
        figure_dir / "best_model_residual_map.png",
    )
    save_selection_frequency(
        selection_frequency,
        figure_dir / "forward_bic_selection_frequency.png",
    )
    save_coefficient_heatmap(
        coefficients, figure_dir / "coefficient_heatmap.png"
    )
    save_coefficient_paths(
        coefficient_paths, figure_dir / "coefficient_paths.png"
    )
    print(f"Saved 9 figures to {figure_dir}")


if __name__ == "__main__":
    main()
