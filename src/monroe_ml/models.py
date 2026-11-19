from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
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


@dataclass
class RegressionEvaluation:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    best_params: dict[str, dict]
    fitted_models: dict[str, BaseEstimator]


@dataclass
class ClassificationEvaluation:
    metrics: pd.DataFrame
    predictions: pd.Series
    best_params: dict
    fitted_model: BaseEstimator


def extract_standardized_coefficients(
    fitted_models: dict[str, BaseEstimator], feature_names: list[str]
) -> pd.DataFrame:
    """Return coefficients on the standardized feature scale, including PCR back-projection."""
    result: dict[str, np.ndarray | list[str]] = {"feature": feature_names}
    for name, fitted in fitted_models.items():
        coefficients = np.asarray(fitted.named_steps["model"].coef_).reshape(-1)
        if "pca" in fitted.named_steps:
            coefficients = fitted.named_steps["pca"].components_.T @ coefficients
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
    regularization = [1.0] if compact else [0.1, 1.0, 10.0, 100.0]
    sparse_alpha = [0.01] if compact else [0.001, 0.01, 0.05, 0.1]
    components = [4] if compact else [4, 6, 8, 10, 12]
    return {
        "OLS": (Pipeline([*_base_steps(), ("model", LinearRegression())]), {}),
        "Ridge": (
            Pipeline([*_base_steps(), ("model", Ridge())]),
            {"model__alpha": regularization},
        ),
        "Lasso": (
            Pipeline([*_base_steps(), ("model", Lasso(max_iter=20_000))]),
            {"model__alpha": sparse_alpha},
        ),
        "Elastic Net": (
            Pipeline([*_base_steps(), ("model", ElasticNet(max_iter=20_000))]),
            {
                "model__alpha": sparse_alpha,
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
            {"pca__n_components": components},
        ),
    }


def evaluate_regression_models(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    compact_grid: bool = False,
) -> RegressionEvaluation:
    folds = GroupKFold(n_splits=n_splits)
    rows: list[dict] = []
    predictions: dict[str, np.ndarray] = {}
    best_params: dict[str, dict] = {}
    fitted_models: dict[str, BaseEstimator] = {}

    for name, (pipeline, grid_values) in _regression_specs(compact_grid).items():
        search = GridSearchCV(
            pipeline,
            param_grid=grid_values,
            scoring="neg_root_mean_squared_error",
            cv=folds,
            n_jobs=-1,
        )
        search.fit(features, target, groups=groups)
        predicted = cross_val_predict(
            search.best_estimator_,
            features,
            target,
            groups=groups,
            cv=folds,
            n_jobs=-1,
        )
        predictions[name] = predicted
        best_params[name] = search.best_params_
        fitted_models[name] = search.best_estimator_
        rows.append(
            {
                "model": name,
                "rmse": float(np.sqrt(mean_squared_error(target, predicted))),
                "mae": float(mean_absolute_error(target, predicted)),
                "r2": float(r2_score(target, predicted)),
            }
        )

    metrics = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    return RegressionEvaluation(
        metrics=metrics,
        predictions=pd.DataFrame(predictions, index=features.index),
        best_params=best_params,
        fitted_models=fitted_models,
    )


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
        param_grid={"model__C": [1.0] if compact_grid else [0.01, 0.1, 1.0, 10.0]},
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
        predictions=pd.Series(probabilities, index=features.index, name="hotspot_probability"),
        best_params=search.best_params_,
        fitted_model=search.best_estimator_,
    )
