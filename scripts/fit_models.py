#!/usr/bin/env python3
"""Fit and compare the course models using grouped cross-validation."""

import argparse
import json
from pathlib import Path

import geopandas as gpd

from nyc_arrest_project.config import load_config
from nyc_arrest_project.features import MODEL_FEATURES
from nyc_arrest_project.models import (
    compute_collinearity_diagnostics,
    compute_regularization_paths,
    evaluate_classification,
    evaluate_regression_models,
    extract_logistic_coefficients,
    extract_standardized_coefficients,
)
from nyc_arrest_project.reporting import (
    build_fold_rmse_table,
    build_selection_frequency,
    prediction_column_name,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit and compare the models for the NYC arrest analysis."
    )
    parser.add_argument("--config", type=Path, default=Path("config/project.yaml"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    artifact_dir = config.paths.artifacts
    data_dir = artifact_dir / "data"
    table_dir = artifact_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    input_path = data_dir / "modeling_input.parquet"
    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing {input_path}. Run scripts/prepare_data.py first."
        )
    model_data = gpd.read_parquet(input_path)
    model_features = model_data[MODEL_FEATURES]
    nta_groups = model_data["nta_name"].fillna(model_data["borough"])

    regression_results = evaluate_regression_models(
        model_features,
        model_data["gi_zscore"],
        nta_groups,
    )
    classification_results = evaluate_classification(
        model_features,
        model_data["hotspot_label"],
        nta_groups,
    )

    for model_name, predictions in regression_results.predictions.items():
        model_data[prediction_column_name(model_name)] = predictions
    model_data["hotspot_probability"] = classification_results.predictions

    best_model = str(regression_results.metrics.iloc[0]["model"])
    model_data["best_model_oof_residual"] = (
        model_data["gi_zscore"] - regression_results.predictions[best_model]
    )

    coefficients = extract_standardized_coefficients(
        regression_results.fitted_models, MODEL_FEATURES
    )
    collinearity = compute_collinearity_diagnostics(model_features)
    coefficient_paths = compute_regularization_paths(
        model_features,
        model_data["gi_zscore"],
    )
    logistic_coefficients = extract_logistic_coefficients(
        classification_results.fitted_model, MODEL_FEATURES
    )
    fold_rmse = build_fold_rmse_table(
        regression_results.metrics,
        regression_results.fold_metrics,
    )
    selection_frequency = build_selection_frequency(
        regression_results.best_params,
        MODEL_FEATURES,
    )

    focus_features = [
        "no_vehicle_available_pct",
        "renter_occupied_pct",
        "poverty_rate_pct",
        "log_median_household_income_usd",
        "bachelors_or_higher_pct",
    ]
    coefficient_focus = (
        coefficients.set_index("feature").loc[focus_features].reset_index()
    )

    model_data.drop(columns="geometry").to_csv(
        data_dir / "tract_modeling_data.csv", index=False
    )
    model_data.to_parquet(data_dir / "tract_modeling_data.parquet", index=False)
    regression_results.metrics.to_csv(
        table_dir / "regression_metrics.csv", index=False
    )
    regression_results.fold_metrics.to_csv(
        table_dir / "regression_fold_metrics.csv", index=False
    )
    fold_rmse.to_csv(table_dir / "regression_fold_rmse_table.csv", index=False)
    selection_frequency.to_csv(
        table_dir / "forward_bic_selection_frequency.csv", index=False
    )
    classification_results.metrics.to_csv(
        table_dir / "classification_metrics.csv", index=False
    )
    coefficients.to_csv(table_dir / "regression_coefficients.csv", index=False)
    coefficient_focus.to_csv(table_dir / "coefficient_focus.csv", index=False)
    coefficient_paths.to_csv(table_dir / "coefficient_paths.csv", index=False)
    collinearity.vif.sort_values("vif", ascending=False).to_csv(
        table_dir / "collinearity_diagnostics.csv", index=False
    )
    logistic_coefficients.to_csv(
        table_dir / "logistic_coefficients.csv", index=False
    )

    highest_vif = collinearity.vif.sort_values("vif", ascending=False).iloc[0]
    diagnostic_summary = {
        "condition_number": collinearity.condition_number,
        "highest_vif_feature": str(highest_vif["feature"]),
        "highest_vif": float(highest_vif["vif"]),
    }
    (table_dir / "diagnostic_summary.json").write_text(
        json.dumps(diagnostic_summary, indent=2), encoding="utf-8"
    )

    best_parameters = {
        "regression": regression_results.best_params,
        "classification": classification_results.best_params,
    }
    (table_dir / "best_parameters.json").write_text(
        json.dumps(best_parameters, indent=2, default=str), encoding="utf-8"
    )

    data_summary = json.loads(
        (data_dir / "data_summary.json").read_text(encoding="utf-8")
    )
    data_summary["best_regression_model"] = best_model
    (table_dir / "data_audit.json").write_text(
        json.dumps(data_summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(data_summary, indent=2))
    print(regression_results.metrics.to_string(index=False))
    print(classification_results.metrics.to_string(index=False))


if __name__ == "__main__":
    main()
