import json

import numpy as np
import pandas as pd

from nyc_arrest_project.data import ACS_FEATURES
from nyc_arrest_project.features import MODEL_FEATURES, prepare_modeling_frame
from nyc_arrest_project.models import (
    ForwardBICSelector,
    compute_collinearity_diagnostics,
    compute_regularization_paths,
    evaluate_classification,
    evaluate_regression_models,
    extract_standardized_coefficients,
)


def _synthetic_frame(rows: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {feature: rng.uniform(1, 100, rows) for feature in ACS_FEATURES}
    data.update(
        {
            "geoid": [f"{index:011d}" for index in range(rows)],
            "nta_name": [f"NTA-{index // 10}" for index in range(rows)],
            "acs_matched": True,
            "gi_zscore": rng.normal(size=rows),
            "hotspot_label": np.tile([0, 0, 0, 1, 0], rows // 5),
        }
    )
    data["median_age_years"][0] = np.nan
    return pd.DataFrame(data)


def test_prepare_modeling_frame_builds_log_features_and_keeps_partial_missing() -> None:
    source = _synthetic_frame()

    prepared = prepare_modeling_frame(source)

    assert len(prepared) == len(source)
    assert set(MODEL_FEATURES).issubset(prepared.columns)
    assert prepared["median_age_years"].isna().sum() == 1
    assert np.isfinite(prepared["log_total_population"]).all()


def test_forward_bic_selector_keeps_signal_and_transforms_width() -> None:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(120, 4))
    target = 3.0 * features[:, 0] + rng.normal(scale=0.2, size=120)

    selector = ForwardBICSelector().fit(features, target)
    transformed = selector.transform(features)

    assert 0 in selector.selected_indices_
    assert transformed.shape == (120, len(selector.selected_indices_))


def test_collinearity_diagnostics_are_finite() -> None:
    prepared = prepare_modeling_frame(_synthetic_frame())

    diagnostics = compute_collinearity_diagnostics(prepared[MODEL_FEATURES])

    assert diagnostics.vif.shape == (len(MODEL_FEATURES), 2)
    assert set(diagnostics.vif.columns) == {"feature", "vif"}
    assert np.isfinite(diagnostics.vif["vif"]).all()
    assert np.isfinite(diagnostics.condition_number)


def test_regularization_paths_cover_models_features_and_alphas() -> None:
    prepared = prepare_modeling_frame(_synthetic_frame())
    alphas = np.array([0.01, 0.1, 1.0])

    paths = compute_regularization_paths(
        prepared[MODEL_FEATURES],
        prepared["gi_zscore"],
        alphas=alphas,
    )

    assert set(paths["model"]) == {"Ridge", "Lasso"}
    assert set(paths["feature"]) == set(MODEL_FEATURES)
    assert set(paths["alpha"]) == set(alphas)
    assert len(paths) == 2 * len(MODEL_FEATURES) * len(alphas)
    assert np.isfinite(paths["coefficient"]).all()


def test_regression_evaluation_returns_all_course_models() -> None:
    prepared = prepare_modeling_frame(_synthetic_frame())

    result = evaluate_regression_models(
        prepared[MODEL_FEATURES],
        prepared["gi_zscore"],
        prepared["nta_name"],
        n_splits=3,
        compact_grid=True,
    )

    expected = {
        "Mean Baseline",
        "Full OLS",
        "Forward-BIC OLS",
        "Ridge",
        "Lasso",
        "Elastic Net",
        "PCR",
    }
    assert set(result.metrics["model"]) == expected
    assert result.predictions.shape == (len(prepared), len(expected))
    assert np.isfinite(
        result.metrics[["rmse", "rmse_sd", "mae", "r2"]].to_numpy()
    ).all()
    assert set(result.metrics["complexity"].astype(str))
    assert result.fold_metrics.groupby("model").size().eq(3).all()
    json.dumps(result.best_params)


def test_classification_evaluation_returns_probabilities_and_auc() -> None:
    prepared = prepare_modeling_frame(_synthetic_frame())

    result = evaluate_classification(
        prepared[MODEL_FEATURES],
        prepared["hotspot_label"],
        prepared["nta_name"],
        n_splits=3,
        compact_grid=True,
    )

    assert result.metrics.loc[0, "model"] == "Logistic Regression"
    assert result.predictions.between(0, 1).all()
    assert 0 <= result.metrics.loc[0, "roc_auc"] <= 1


def test_extract_standardized_coefficients_handles_selection_and_pcr() -> None:
    prepared = prepare_modeling_frame(_synthetic_frame())
    result = evaluate_regression_models(
        prepared[MODEL_FEATURES],
        prepared["gi_zscore"],
        prepared["nta_name"],
        n_splits=3,
        compact_grid=True,
    )

    coefficients = extract_standardized_coefficients(result.fitted_models, MODEL_FEATURES)

    expected = {
        "feature",
        "Full OLS",
        "Forward-BIC OLS",
        "Ridge",
        "Lasso",
        "Elastic Net",
        "PCR",
    }
    assert coefficients.shape == (len(MODEL_FEATURES), len(expected))
    assert set(coefficients.columns) == expected
    assert "Mean Baseline" not in coefficients.columns
