#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from monroe_ml.config import load_config
from monroe_ml.data import (
    aggregate_arrests_by_tract,
    load_acs,
    load_arrests,
    load_tracts,
    merge_tracts_with_acs,
)
from monroe_ml.features import MODEL_FEATURES, prepare_modeling_frame
from monroe_ml.models import (
    evaluate_classification,
    evaluate_regression_models,
    extract_logistic_coefficients,
    extract_standardized_coefficients,
)
from monroe_ml.spatial import compute_local_g
from monroe_ml.visualization import (
    save_arrest_count_map,
    save_coefficient_heatmap,
    save_gi_map,
    save_prediction_scatter,
    save_regression_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the simplified NYC arrest hotspot project.")
    parser.add_argument("--config", type=Path, default=Path("config/project.yaml"))
    parser.add_argument("--permutations", type=int, default=99)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    artifact_root = config.paths.artifacts
    data_dir = artifact_root / "data"
    table_dir = artifact_root / "tables"
    figure_dir = artifact_root / "figures"
    for directory in (data_dir, table_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)

    arrests = load_arrests(config.paths.arrests, config.analysis_year)
    tracts = load_tracts(config.paths.tracts)
    acs = load_acs(config.paths.acs)
    aggregation = aggregate_arrests_by_tract(tracts, arrests)
    tract_data = merge_tracts_with_acs(aggregation.tracts, acs)
    tract_data = compute_local_g(
        tract_data,
        permutations=args.permutations,
        seed=config.seed,
    )
    modeling = prepare_modeling_frame(tract_data)

    features = modeling[MODEL_FEATURES]
    groups = modeling["nta_name"].fillna(modeling["borough"])
    regression = evaluate_regression_models(
        features,
        modeling["gi_zscore"],
        groups,
    )
    classification = evaluate_classification(
        features,
        modeling["hotspot_label"],
        groups,
    )

    for model_name, predicted in regression.predictions.items():
        modeling[f"pred_{model_name.lower().replace(' ', '_')}"] = predicted
    modeling["hotspot_probability"] = classification.predictions

    coefficients = extract_standardized_coefficients(
        regression.fitted_models, MODEL_FEATURES
    )
    logistic_coefficients = extract_logistic_coefficients(
        classification.fitted_model, MODEL_FEATURES
    )
    best_model = str(regression.metrics.iloc[0]["model"])

    modeling.drop(columns="geometry").to_csv(data_dir / "tract_modeling_data.csv", index=False)
    modeling.to_parquet(data_dir / "tract_modeling_data.parquet", index=False)
    regression.metrics.to_csv(table_dir / "regression_metrics.csv", index=False)
    classification.metrics.to_csv(table_dir / "classification_metrics.csv", index=False)
    coefficients.to_csv(table_dir / "regression_coefficients.csv", index=False)
    logistic_coefficients.to_csv(table_dir / "logistic_coefficients.csv", index=False)

    parameters = {
        "regression": regression.best_params,
        "classification": classification.best_params,
    }
    (table_dir / "best_parameters.json").write_text(
        json.dumps(parameters, indent=2, default=str), encoding="utf-8"
    )
    audit = {
        "analysis_year": config.analysis_year,
        "valid_arrests_loaded": len(arrests),
        "assigned_arrests": aggregation.assigned_arrests,
        "unmatched_arrests": aggregation.unmatched_arrests,
        "assignment_rate": aggregation.assigned_arrests / len(arrests),
        "census_tracts": len(tract_data),
        "acs_matched_tracts": int(tract_data["acs_matched"].sum()),
        "modeling_tracts": len(modeling),
        "hotspot_tracts": int(modeling["hotspot_label"].sum()),
        "best_regression_model": best_model,
    }
    (table_dir / "data_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )

    save_arrest_count_map(tract_data, figure_dir / "arrest_count_map.png")
    save_gi_map(tract_data, figure_dir / "gi_zscore_map.png")
    save_regression_metrics(regression.metrics, figure_dir / "regression_metrics.png")
    save_prediction_scatter(
        modeling["gi_zscore"],
        regression.predictions[best_model],
        best_model,
        figure_dir / "best_model_scatter.png",
    )
    save_coefficient_heatmap(coefficients, figure_dir / "coefficient_heatmap.png")

    print(json.dumps(audit, indent=2))
    print(regression.metrics.to_string(index=False))
    print(classification.metrics.to_string(index=False))


if __name__ == "__main__":
    main()
