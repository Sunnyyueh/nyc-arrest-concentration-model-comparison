from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely import from_wkt

ACS_FEATURES = [
    "total_population",
    "median_age_years",
    "median_household_income_usd",
    "unemployment_rate_pct",
    "poverty_rate_pct",
    "bachelors_or_higher_pct",
    "foreign_born_pct",
    "public_transit_commute_pct",
    "housing_vacancy_pct",
    "renter_occupied_pct",
    "no_vehicle_available_pct",
    "median_gross_rent_usd",
    "gini_index",
]


@dataclass(frozen=True)
class AggregationResult:
    tracts: gpd.GeoDataFrame
    assigned_arrests: int
    unmatched_arrests: int


def load_arrests(path: Path, year: int, chunksize: int = 500_000) -> pd.DataFrame:
    """Load valid arrest coordinates for one calendar year without reading all rows at once."""
    selected: list[pd.DataFrame] = []
    columns = ["ARREST_DATE", "Latitude", "Longitude"]
    for chunk in pd.read_csv(path, usecols=columns, chunksize=chunksize):
        dates = pd.to_datetime(chunk["ARREST_DATE"], format="%m/%d/%Y", errors="coerce")
        latitude = pd.to_numeric(chunk["Latitude"], errors="coerce")
        longitude = pd.to_numeric(chunk["Longitude"], errors="coerce")
        valid = (
            dates.dt.year.eq(year)
            & latitude.between(40.0, 42.0)
            & longitude.between(-75.0, -72.0)
        )
        if valid.any():
            selected.append(
                pd.DataFrame(
                    {
                        "arrest_date": dates.loc[valid],
                        "latitude": latitude.loc[valid],
                        "longitude": longitude.loc[valid],
                    }
                ).reset_index(drop=True)
            )
    if not selected:
        return pd.DataFrame(
            {
                "arrest_date": pd.Series(dtype="datetime64[ns]"),
                "latitude": pd.Series(dtype="float64"),
                "longitude": pd.Series(dtype="float64"),
            }
        )
    return pd.concat(selected, ignore_index=True)


def load_tracts(path: Path) -> gpd.GeoDataFrame:
    columns = ["GEOID", "BoroName", "NTAName", "the_geom"]
    frame = pd.read_csv(path, usecols=columns, dtype={"GEOID": "string"})
    if frame["GEOID"].duplicated().any():
        raise ValueError("Census tract GEOIDs must be unique.")
    geometry = from_wkt(frame.pop("the_geom").to_numpy())
    frame = frame.rename(
        columns={"GEOID": "geoid", "BoroName": "borough", "NTAName": "nta_name"}
    )
    return gpd.GeoDataFrame(frame, geometry=geometry, crs="EPSG:4326")


def load_acs(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"GEOID": "string"})
    missing = sorted({"GEOID", *ACS_FEATURES} - set(frame.columns))
    if missing:
        raise ValueError(f"ACS file is missing required columns: {missing}")
    frame = frame.rename(columns={"GEOID": "geoid"})
    if frame["geoid"].duplicated().any():
        raise ValueError("ACS GEOIDs must be unique.")
    for feature in ACS_FEATURES:
        frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
    return frame


def aggregate_arrests_by_tract(
    tracts: gpd.GeoDataFrame, arrests: pd.DataFrame
) -> AggregationResult:
    points = gpd.GeoDataFrame(
        arrests.copy(),
        geometry=gpd.points_from_xy(arrests["longitude"], arrests["latitude"]),
        crs="EPSG:4326",
    )
    if tracts.crs != points.crs:
        points = points.to_crs(tracts.crs)
    joined = gpd.sjoin(
        points,
        tracts[["geoid", "geometry"]],
        how="left",
        predicate="within",
    )
    counts = joined["geoid"].value_counts()
    result = tracts.copy()
    result["arrest_count"] = result["geoid"].map(counts).fillna(0).astype(int)
    assigned = int(joined["geoid"].notna().sum())
    return AggregationResult(
        tracts=result,
        assigned_arrests=assigned,
        unmatched_arrests=int(len(joined) - assigned),
    )


def merge_tracts_with_acs(
    tracts: gpd.GeoDataFrame, acs: pd.DataFrame
) -> gpd.GeoDataFrame:
    selected = acs[["geoid", *ACS_FEATURES]].copy()
    merged = tracts.merge(selected, on="geoid", how="left", validate="one_to_one", indicator=True)
    merged["acs_matched"] = merged.pop("_merge").eq("both")
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=tracts.crs)
