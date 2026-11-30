import re
from collections import Counter

import pandas as pd


def prediction_column_name(model_name: str) -> str:
    """Return the column name used for one model's out-of-fold predictions."""
    short_name = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    return f"pred_{short_name}"


def build_fold_rmse_table(
    model_metrics: pd.DataFrame,
    fold_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Place each model's fold RMSE values beside one another in ranked order."""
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
    """Count how often Forward-BIC selected each predictor in the outer folds."""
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
