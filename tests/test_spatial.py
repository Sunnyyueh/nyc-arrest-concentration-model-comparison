import geopandas as gpd
import numpy as np
from shapely.geometry import box

from nyc_arrest_project.spatial import build_queen_weights, compute_local_g


def _grid() -> gpd.GeoDataFrame:
    records = []
    geometry = []
    for row in range(3):
        for column in range(3):
            records.append({"geoid": f"{row}{column}"})
            geometry.append(box(column, row, column + 1, row + 1))
    return gpd.GeoDataFrame(records, geometry=geometry, crs="EPSG:4326")


def test_queen_weights_are_row_standardized_without_islands() -> None:
    weights = build_queen_weights(_grid())

    assert not weights.islands
    assert weights.transform == "R"
    assert set(weights.id_order) == {f"{row}{column}" for row in range(3) for column in range(3)}


def test_compute_local_g_returns_finite_z_scores_and_binary_label() -> None:
    tracts = _grid()
    tracts["arrest_count"] = np.arange(1, 10)

    result = compute_local_g(tracts, permutations=0, seed=42)

    assert result["gi_zscore"].notna().all()
    assert set(result["hotspot_label"].unique()).issubset({0, 1})
    assert (result["hotspot_label"] == (result["gi_zscore"] > 1.96).astype(int)).all()
