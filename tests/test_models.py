import numpy as np
import pandas as pd

from monroe_ml.data import ACS_FEATURES
from monroe_ml.features import MODEL_FEATURES, prepare_modeling_frame
from monroe_ml.models import (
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


def test_regression_evaluation_returns_all_course_models() -> None:
    prepared = prepare_modeling_frame(_synthetic_frame())

    result = evaluate_regression_models(
        prepared[MODEL_FEATURES],
        prepared["gi_zscore"],
        prepared["nta_name"],
        n_splits=3,
        compact_grid=True,
    )

    assert set(result.metrics["model"]) == {"OLS", "Ridge", "Lasso", "Elastic Net", "PCR"}
    assert result.predictions.shape == (len(prepared), 5)
    assert np.isfinite(result.metrics[["rmse", "mae", "r2"]].to_numpy()).all()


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


def test_extract_standardized_coefficients_handles_pcr() -> None:
    prepared = prepare_modeling_frame(_synthetic_frame())
    result = evaluate_regression_models(
        prepared[MODEL_FEATURES],
        prepared["gi_zscore"],
        prepared["nta_name"],
        n_splits=3,
        compact_grid=True,
    )

    coefficients = extract_standardized_coefficients(result.fitted_models, MODEL_FEATURES)

    assert coefficients.shape == (len(MODEL_FEATURES), 6)
    assert set(coefficients.columns) == {"feature", "OLS", "Ridge", "Lasso", "Elastic Net", "PCR"}
