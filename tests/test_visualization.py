from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from nyc_arrest_project.visualization import (
    save_fold_rmse_plot,
    save_residual_map,
    save_selection_frequency,
)


def _assert_nonempty_png(path: Path) -> None:
    assert path.exists()
    assert path.stat().st_size > 1_000


def test_save_fold_rmse_plot_creates_png(tmp_path: Path) -> None:
    fold_metrics = pd.DataFrame(
        {
            "model": ["Model A", "Model A", "Model A", "Model B", "Model B", "Model B"],
            "fold": [1, 2, 3, 1, 2, 3],
            "rmse": [0.40, 0.45, 0.42, 0.46, 0.48, 0.44],
        }
    )
    pooled_metrics = pd.DataFrame(
        {"model": ["Model A", "Model B"], "rmse": [0.423, 0.461]}
    )
    output = tmp_path / "fold_rmse.png"

    save_fold_rmse_plot(fold_metrics, pooled_metrics, output)

    _assert_nonempty_png(output)


def test_save_selection_frequency_creates_png(tmp_path: Path) -> None:
    frequencies = pd.DataFrame(
        {
            "feature": [
                "no_vehicle_available_pct",
                "poverty_rate_pct",
                "unemployment_rate_pct",
            ],
            "fold_count": [5, 3, 2],
            "total_folds": [5, 5, 5],
        }
    )
    output = tmp_path / "selection_frequency.png"

    save_selection_frequency(frequencies, output)

    _assert_nonempty_png(output)


def test_save_residual_map_creates_png(tmp_path: Path) -> None:
    tracts = gpd.GeoDataFrame(
        {"geoid": ["1", "2"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    residuals = pd.Series([0.7, -0.4])
    output = tmp_path / "residual_map.png"

    save_residual_map(tracts, residuals, "Forward-BIC OLS", output)

    _assert_nonempty_png(output)
