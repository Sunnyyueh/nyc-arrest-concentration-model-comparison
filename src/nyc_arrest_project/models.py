from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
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
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y
from statsmodels.stats.outliers_influence import variance_inflation_factor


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
    """Select columns by greedy forward minimization of OLS BIC."""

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


def _standardized_matrix(features: pd.DataFrame) -> np.ndarray:
    imputed = SimpleImputer(strategy="median").fit_transform(features)
    return StandardScaler().fit_transform(imputed)


def compute_collinearity_diagnostics(features: pd.DataFrame) -> CollinearityDiagnostics:
    """Calculate VIF and the standardized cross-product condition number."""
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
    """Fit standardized Ridge and Lasso paths for coefficient interpretation."""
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
                for feature, coefficient in zip(features.columns, model.coef_, strict=True)
            )
    return pd.DataFrame(rows)


def extract_standardized_coefficients(
    fitted_models: dict[str, BaseEstimator], feature_names: list[str]
) -> pd.DataFrame:
    """Return coefficients on the standardized feature scale, including PCR back-projection."""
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
    regularization = [1.0] if compact else [0.1, 1.0, 10.0, 100.0]
    sparse_alpha = [0.01] if compact else [0.001, 0.01, 0.05, 0.1]
    components = [4] if compact else [4, 6, 8, 10, 12]
    return {
        "Mean Baseline": (Pipeline([("model", DummyRegressor(strategy="mean"))]), {}),
        "Full OLS": (Pipeline([*_base_steps(), ("model", LinearRegression())]), {}),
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


def _model_complexity(name: str, fitted: BaseEstimator, feature_count: int) -> str:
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
                        np.sqrt(mean_squared_error(target.iloc[test_index], fold_prediction))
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
