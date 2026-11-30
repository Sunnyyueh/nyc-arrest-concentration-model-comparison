from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from nyc_arrest_project.data import (
    ACS_FEATURES,
    aggregate_arrests_by_tract,
    load_acs,
    load_arrests,
    merge_tracts_with_acs,
)


def test_load_arrests_filters_year_and_invalid_coordinates(tmp_path: Path) -> None:
    path = tmp_path / "arrests.csv"
    pd.DataFrame(
        {
            "ARREST_DATE": ["01/02/2025", "12/31/2024", "03/04/2025"],
            "Latitude": [40.70, 40.71, None],
            "Longitude": [-73.90, -73.91, -73.92],
        }
    ).to_csv(path, index=False)

    arrests = load_arrests(path, year=2025, chunksize=2)

    assert len(arrests) == 1
    assert arrests.iloc[0]["arrest_date"].year == 2025
    assert arrests.iloc[0]["longitude"] == -73.90


def test_aggregate_arrests_keeps_zero_count_tracts() -> None:
    tracts = gpd.GeoDataFrame(
        {
            "geoid": ["001", "002"],
            "borough": ["A", "A"],
            "nta_name": ["North", "South"],
        },
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    arrests = pd.DataFrame(
        {
            "arrest_date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "latitude": [0.5, 0.75],
            "longitude": [0.5, 3.0],
        }
    )

    result = aggregate_arrests_by_tract(tracts, arrests)

    assert result.assigned_arrests == 1
    assert result.unmatched_arrests == 1
    assert result.tracts["arrest_count"].tolist() == [1, 0]


def test_load_and_merge_acs_preserves_geoid_and_features(tmp_path: Path) -> None:
    acs_path = tmp_path / "acs.csv"
    row = {feature: 1.0 for feature in ACS_FEATURES}
    pd.DataFrame([{"GEOID": "001", **row}]).to_csv(acs_path, index=False)
    tracts = gpd.GeoDataFrame(
        {"geoid": ["001"], "borough": ["A"], "nta_name": ["North"]},
        geometry=[box(0, 0, 1, 1)],
        crs="EPSG:4326",
    )

    acs = load_acs(acs_path)
    merged = merge_tracts_with_acs(tracts, acs)

    assert acs.loc[0, "geoid"] == "001"
    assert merged.loc[0, "total_population"] == 1.0
    assert merged.loc[0, "acs_matched"]
