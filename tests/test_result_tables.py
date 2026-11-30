import pandas as pd

from nyc_arrest_project.reporting import (
    build_fold_rmse_table,
    build_selection_frequency,
    prediction_column_name,
)


def test_prediction_column_name_is_safe_and_readable() -> None:
    assert prediction_column_name("Forward-BIC OLS") == "pred_forward_bic_ols"
    assert prediction_column_name("Elastic Net") == "pred_elastic_net"


def test_fold_rmse_table_follows_overall_model_order() -> None:
    metrics = pd.DataFrame(
        {"model": ["Model B", "Model A"], "rmse": [0.40, 0.50]}
    )
    fold_metrics = pd.DataFrame(
        {
            "model": ["Model A", "Model B", "Model A", "Model B"],
            "fold": [1, 1, 2, 2],
            "rmse": [0.51, 0.41, 0.49, 0.39],
        }
    )

    table = build_fold_rmse_table(metrics, fold_metrics)

    assert table["model"].tolist() == ["Model B", "Model A"]
    assert table.columns.tolist() == ["model", "fold_1", "fold_2"]
    assert table.loc[0, ["fold_1", "fold_2"]].tolist() == [0.41, 0.39]


def test_selection_frequency_counts_forward_bic_outer_folds() -> None:
    best_parameters = {
        "Forward-BIC OLS": {
            "outer_folds": [
                {"selected_features": ["population", "poverty"]},
                {"selected_features": ["population"]},
                {"selected_features": ["population", "income"]},
            ]
        }
    }

    table = build_selection_frequency(
        best_parameters,
        ["population", "poverty", "income", "age"],
    )

    assert table["feature"].tolist() == ["population", "income", "poverty"]
    assert table["fold_count"].tolist() == [3, 1, 1]
    assert table["total_folds"].tolist() == [3, 3, 3]
