#!/usr/bin/env python3
"""Fit the course models and compare them with grouped cross-validation."""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    StratifiedGroupKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y
from statsmodels.stats.outliers_influence import variance_inflation_factor

from prepare_data import ARTIFACTS_DIR, MODEL_FEATURES

PREPARED_DATA_DIR = ARTIFACTS_DIR / "data"
TABLE_DIR = ARTIFACTS_DIR / "tables"


@dataclass
class RegressionEvaluation:
    metrics: pd.DataFrame
    fold_metrics: pd.DataFrame
    predictions: pd.DataFrame
    best_params: dict[str, dict]
    fitted_models: dict[str, BaseEstimator]


@dataclass
class ClassificationEvaluation:
    metrics: pd.DataFrame
    predictions: pd.Series
    best_params: dict
    fitted_model: BaseEstimator


@dataclass
class CollinearityDiagnostics:
    vif: pd.DataFrame
    condition_number: float


class ForwardBICSelector(TransformerMixin, BaseEstimator):
    """Select predictors by adding the variable that gives the lowest OLS BIC."""

    def __init__(self, min_features: int = 1, tolerance: float = 1e-8) -> None:
        self.min_features = min_features
        self.tolerance = tolerance

    def fit(self, X, y):
        features, target = check_X_y(X, y, ensure_all_finite=True)
        if self.min_features < 1:
            raise ValueError("min_features must be at least 1")
        if self.min_features > features.shape[1]:
            raise ValueError("min_features cannot exceed the number of columns")

        selected: list[int] = []
        remaining = list(range(features.shape[1]))
        current_bic = float(sm.OLS(target, np.ones((len(target), 1))).fit().bic)

        while remaining:
            candidates: list[tuple[float, int]] = []
            for index in remaining:
                columns = [*selected, index]
                design = sm.add_constant(features[:, columns], has_constant="add")
                bic = float(sm.OLS(target, design).fit().bic)
                candidates.append((bic, index))

            best_bic, best_index = min(candidates, key=lambda item: item[0])
            must_add = len(selected) < self.min_features
            if not must_add and best_bic >= current_bic - self.tolerance:
                break
            selected.append(best_index)
            remaining.remove(best_index)
            current_bic = best_bic

        self.selected_indices_ = np.asarray(selected, dtype=int)
        self.n_features_in_ = features.shape[1]
        self.bic_ = current_bic
        return self

    def transform(self, X):
        check_is_fitted(self, "selected_indices_")
        features = check_array(X, ensure_all_finite=True)
        if features.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of columns than the fitted data")
        return features[:, self.selected_indices_]


# 1. Model definitions and diagnostics
def _standardized_matrix(features: pd.DataFrame) -> np.ndarray:
    imputed = SimpleImputer(strategy="median").fit_transform(features)
    return StandardScaler().fit_transform(imputed)


def compute_collinearity_diagnostics(
    features: pd.DataFrame,
) -> CollinearityDiagnostics:
    standardized = _standardized_matrix(features)
    vif_values = [
        float(variance_inflation_factor(standardized, column))
        for column in range(standardized.shape[1])
    ]
    vif = pd.DataFrame({"feature": list(features.columns), "vif": vif_values})
    condition_number = float(np.linalg.cond(standardized.T @ standardized))
    return CollinearityDiagnostics(vif=vif, condition_number=condition_number)


def compute_regularization_paths(
    features: pd.DataFrame,
    target: pd.Series,
    alphas: np.ndarray | None = None,
) -> pd.DataFrame:
    alpha_values = np.logspace(-4, 3, 30) if alphas is None else np.asarray(alphas)
    standardized = _standardized_matrix(features)
    rows: list[dict[str, str | float]] = []
    for model_name, model_type in (("Ridge", Ridge), ("Lasso", Lasso)):
        for alpha in alpha_values:
            model = model_type(alpha=float(alpha), max_iter=20_000)
            model.fit(standardized, target)
            rows.extend(
                {
                    "model": model_name,
                    "alpha": float(alpha),
                    "feature": feature,
                    "coefficient": float(coefficient),
                }
                for feature, coefficient in zip(
                    features.columns, model.coef_, strict=True
                )
            )
    return pd.DataFrame(rows)


def extract_standardized_coefficients(
    fitted_models: dict[str, BaseEstimator], feature_names: list[str]
) -> pd.DataFrame:
    result: dict[str, np.ndarray | list[str]] = {"feature": feature_names}
    for name, fitted in fitted_models.items():
        if name == "Mean Baseline":
            continue
        coefficients = np.asarray(fitted.named_steps["model"].coef_).reshape(-1)
        if "pca" in fitted.named_steps:
            coefficients = fitted.named_steps["pca"].components_.T @ coefficients
        if "selector" in fitted.named_steps:
            selected = fitted.named_steps["selector"].selected_indices_
            expanded = np.zeros(len(feature_names))
            expanded[selected] = coefficients
            coefficients = expanded
        result[name] = coefficients
    return pd.DataFrame(result)


def extract_logistic_coefficients(
    fitted_model: BaseEstimator, feature_names: list[str]
) -> pd.DataFrame:
    coefficients = np.asarray(fitted_model.named_steps["model"].coef_).reshape(-1)
    return pd.DataFrame(
        {"feature": feature_names, "standardized_log_odds": coefficients}
    ).sort_values("standardized_log_odds", key=np.abs, ascending=False)


def _base_steps() -> list[tuple[str, BaseEstimator]]:
    return [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]


def _regression_specs(compact: bool) -> dict[str, tuple[Pipeline, dict]]:
    ridge_values = [1.0] if compact else [0.1, 1.0, 10.0, 100.0]
    sparse_values = [0.01] if compact else [0.001, 0.01, 0.05, 0.1]
    component_values = [4] if compact else [4, 6, 8, 10, 12]
    return {
        "Mean Baseline": (
            Pipeline([("model", DummyRegressor(strategy="mean"))]),
            {},
        ),
        "Full OLS": (
            Pipeline([*_base_steps(), ("model", LinearRegression())]),
            {},
        ),
        "Forward-BIC OLS": (
            Pipeline(
                [
                    *_base_steps(),
                    ("selector", ForwardBICSelector()),
                    ("model", LinearRegression()),
                ]
            ),
            {},
        ),
        "Ridge": (
            Pipeline([*_base_steps(), ("model", Ridge())]),
            {"model__alpha": ridge_values},
        ),
        "Lasso": (
            Pipeline([*_base_steps(), ("model", Lasso(max_iter=20_000))]),
            {"model__alpha": sparse_values},
        ),
        "Elastic Net": (
            Pipeline([*_base_steps(), ("model", ElasticNet(max_iter=20_000))]),
            {
                "model__alpha": sparse_values,
                "model__l1_ratio": [0.5] if compact else [0.25, 0.5, 0.75],
            },
        ),
        "PCR": (
            Pipeline(
                [
                    *_base_steps(),
                    ("pca", PCA()),
                    ("model", LinearRegression()),
                ]
            ),
            {"pca__n_components": component_values},
        ),
    }


def _fit_regression_estimator(
    pipeline: Pipeline,
    grid_values: dict,
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    inner_splits: int,
) -> tuple[BaseEstimator, dict]:
    if not grid_values:
        estimator = clone(pipeline).fit(features, target)
        return estimator, {}

    available_groups = int(pd.Series(groups).nunique())
    folds = GroupKFold(n_splits=min(inner_splits, available_groups))
    search = GridSearchCV(
        clone(pipeline),
        param_grid=grid_values,
        scoring="neg_root_mean_squared_error",
        cv=folds,
        n_jobs=-1,
    )
    search.fit(features, target, groups=groups)
    return search.best_estimator_, dict(search.best_params_)


def _model_complexity(
    name: str, fitted: BaseEstimator, feature_count: int
) -> str:
    if name == "Mean Baseline":
        return "1 mean"
    if name == "Forward-BIC OLS":
        count = len(fitted.named_steps["selector"].selected_indices_)
        return f"{count} predictors"
    if name in {"Lasso", "Elastic Net"}:
        coefficients = np.asarray(fitted.named_steps["model"].coef_).reshape(-1)
        return f"{int(np.count_nonzero(np.abs(coefficients) > 1e-10))} nonzero"
    if name == "PCR":
        return f"{int(fitted.named_steps['pca'].n_components_)} components"
    return f"{feature_count} predictors"


def _selection_details(
    name: str,
    fitted: BaseEstimator,
    feature_names: list[str],
) -> dict[str, list[str]]:
    if name != "Forward-BIC OLS":
        return {}
    selected = fitted.named_steps["selector"].selected_indices_
    return {"selected_features": [feature_names[index] for index in selected]}


# 2. Five outer NTA-grouped folds compare each regression model
def evaluate_regression_models(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    inner_splits: int = 3,
    compact_grid: bool = False,
) -> RegressionEvaluation:
    folds = GroupKFold(n_splits=n_splits)
    rows: list[dict] = []
    fold_rows: list[dict] = []
    predictions: dict[str, np.ndarray] = {}
    best_params: dict[str, dict] = {}
    fitted_models: dict[str, BaseEstimator] = {}
    feature_names = list(features.columns)

    for name, (pipeline, grid_values) in _regression_specs(compact_grid).items():
        predicted = np.full(len(features), np.nan)
        outer_parameters: list[dict] = []
        for fold_number, (train_index, test_index) in enumerate(
            folds.split(features, target, groups), start=1
        ):
            train_features = features.iloc[train_index]
            train_target = target.iloc[train_index]
            train_groups = groups.iloc[train_index]
            estimator, parameters = _fit_regression_estimator(
                pipeline,
                grid_values,
                train_features,
                train_target,
                train_groups,
                inner_splits,
            )
            fold_prediction = estimator.predict(features.iloc[test_index])
            predicted[test_index] = fold_prediction
            selection = _selection_details(name, estimator, feature_names)
            outer_parameters.append({**parameters, **selection})
            fold_rows.append(
                {
                    "model": name,
                    "fold": fold_number,
                    "rmse": float(
                        np.sqrt(
                            mean_squared_error(
                                target.iloc[test_index], fold_prediction
                            )
                        )
                    ),
                }
            )

        fitted, full_parameters = _fit_regression_estimator(
            pipeline,
            grid_values,
            features,
            target,
            groups,
            inner_splits,
        )
        full_parameters = {
            **full_parameters,
            **_selection_details(name, fitted, feature_names),
        }
        predictions[name] = predicted
        best_params[name] = {
            "full_fit": full_parameters,
            "outer_folds": outer_parameters,
        }
        fitted_models[name] = fitted
        model_fold_rmse = [
            row["rmse"] for row in fold_rows if row["model"] == name
        ]
        rows.append(
            {
                "model": name,
                "rmse": float(np.sqrt(mean_squared_error(target, predicted))),
                "rmse_sd": float(np.std(model_fold_rmse, ddof=1)),
                "mae": float(mean_absolute_error(target, predicted)),
                "r2": float(r2_score(target, predicted)),
                "complexity": _model_complexity(name, fitted, len(feature_names)),
            }
        )

    metrics = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    return RegressionEvaluation(
        metrics=metrics,
        fold_metrics=pd.DataFrame(fold_rows),
        predictions=pd.DataFrame(predictions, index=features.index),
        best_params=best_params,
        fitted_models=fitted_models,
    )


# 3. Logistic regression is a secondary check for the hotspot label
def evaluate_classification(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    compact_grid: bool = False,
) -> ClassificationEvaluation:
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    pipeline = Pipeline(
        [
            *_base_steps(),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=10_000,
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )
    search = GridSearchCV(
        pipeline,
        param_grid={
            "model__C": [1.0] if compact_grid else [0.01, 0.1, 1.0, 10.0]
        },
        scoring="average_precision",
        cv=folds,
        n_jobs=-1,
    )
    search.fit(features, target, groups=groups)
    probabilities = cross_val_predict(
        search.best_estimator_,
        features,
        target,
        groups=groups,
        cv=folds,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    labels = (probabilities >= 0.5).astype(int)
    metrics = pd.DataFrame(
        [
            {
                "model": "Logistic Regression",
                "roc_auc": float(roc_auc_score(target, probabilities)),
                "pr_auc": float(average_precision_score(target, probabilities)),
                "precision": float(precision_score(target, labels, zero_division=0)),
                "recall": float(recall_score(target, labels, zero_division=0)),
                "f1": float(f1_score(target, labels, zero_division=0)),
            }
        ]
    )
    return ClassificationEvaluation(
        metrics=metrics,
        predictions=pd.Series(
            probabilities, index=features.index, name="hotspot_probability"
        ),
        best_params=search.best_params_,
        fitted_model=search.best_estimator_,
    )


# 4. Small helpers for the saved result tables
def prediction_column_name(model_name: str) -> str:
    short_name = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    return f"pred_{short_name}"


def build_fold_rmse_table(
    model_metrics: pd.DataFrame,
    fold_metrics: pd.DataFrame,
) -> pd.DataFrame:
    model_order = model_metrics["model"].tolist()
    table = fold_metrics.pivot(index="model", columns="fold", values="rmse")
    table = table.reindex(model_order).reset_index()
    return table.rename(
        columns={fold: f"fold_{fold}" for fold in fold_metrics["fold"].unique()}
    )


def build_selection_frequency(
    best_parameters: dict[str, dict],
    feature_names: list[str],
) -> pd.DataFrame:
    outer_folds = best_parameters["Forward-BIC OLS"]["outer_folds"]
    counts = Counter(
        feature
        for fold in outer_folds
        for feature in fold.get("selected_features", [])
    )
    rows = [
        {
            "feature": feature,
            "fold_count": counts[feature],
            "total_folds": len(outer_folds),
        }
        for feature in feature_names
        if counts[feature] > 0
    ]
    return pd.DataFrame(rows).sort_values(
        ["fold_count", "feature"], ascending=[False, True], ignore_index=True
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare the regression models and save their results."
    )
    return parser.parse_args()


# 5. Run the complete model comparison and save the result tables
def main() -> None:
    parse_args()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    input_path = PREPARED_DATA_DIR / "modeling_input.parquet"
    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing {input_path}. Run prepare_data.py first."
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
        PREPARED_DATA_DIR / "tract_modeling_data.csv", index=False
    )
    model_data.to_parquet(
        PREPARED_DATA_DIR / "tract_modeling_data.parquet", index=False
    )
    regression_results.metrics.to_csv(
        TABLE_DIR / "regression_metrics.csv", index=False
    )
    regression_results.fold_metrics.to_csv(
        TABLE_DIR / "regression_fold_metrics.csv", index=False
    )
    fold_rmse.to_csv(TABLE_DIR / "regression_fold_rmse_table.csv", index=False)
    selection_frequency.to_csv(
        TABLE_DIR / "forward_bic_selection_frequency.csv", index=False
    )
    classification_results.metrics.to_csv(
        TABLE_DIR / "classification_metrics.csv", index=False
    )
    coefficients.to_csv(TABLE_DIR / "regression_coefficients.csv", index=False)
    coefficient_focus.to_csv(TABLE_DIR / "coefficient_focus.csv", index=False)
    coefficient_paths.to_csv(TABLE_DIR / "coefficient_paths.csv", index=False)
    collinearity.vif.sort_values("vif", ascending=False).to_csv(
        TABLE_DIR / "collinearity_diagnostics.csv", index=False
    )
    logistic_coefficients.to_csv(
        TABLE_DIR / "logistic_coefficients.csv", index=False
    )

    highest_vif = collinearity.vif.sort_values("vif", ascending=False).iloc[0]
    diagnostic_summary = {
        "condition_number": collinearity.condition_number,
        "highest_vif_feature": str(highest_vif["feature"]),
        "highest_vif": float(highest_vif["vif"]),
    }
    (TABLE_DIR / "diagnostic_summary.json").write_text(
        json.dumps(diagnostic_summary, indent=2), encoding="utf-8"
    )

    best_parameters = {
        "regression": regression_results.best_params,
        "classification": classification_results.best_params,
    }
    (TABLE_DIR / "best_parameters.json").write_text(
        json.dumps(best_parameters, indent=2, default=str), encoding="utf-8"
    )

    data_summary = json.loads(
        (PREPARED_DATA_DIR / "data_summary.json").read_text(encoding="utf-8")
    )
    data_summary["best_regression_model"] = best_model
    (TABLE_DIR / "data_audit.json").write_text(
        json.dumps(data_summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(data_summary, indent=2))
    print(regression_results.metrics.to_string(index=False))
    print(classification_results.metrics.to_string(index=False))


if __name__ == "__main__":
    main()
