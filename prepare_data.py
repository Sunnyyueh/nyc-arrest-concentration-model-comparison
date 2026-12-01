#!/usr/bin/env python3
"""Prepare one census-tract row for each area used in the model comparison."""

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from esda import G_Local
from libpysal.weights import Queen, W
from scipy.spatial.distance import cdist
from shapely import from_wkt

# Files used in the project
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
PREPARED_DATA_DIR = ARTIFACTS_DIR / "data"

ARREST_FILE = DATA_DIR / "nypd_arrests_2025.csv"
TRACT_FILE = DATA_DIR / "2020_census_tracts.csv"
ACS_FILE = DATA_DIR / "acs_2020_2024_nyc_tract_features.csv"

ANALYSIS_YEAR = 2025
RANDOM_SEED = 42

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

LOG_FEATURES = {
    "total_population": "log_total_population",
    "median_household_income_usd": "log_median_household_income_usd",
    "median_gross_rent_usd": "log_median_gross_rent_usd",
}

MODEL_FEATURES = [LOG_FEATURES.get(feature, feature) for feature in ACS_FEATURES]


@dataclass(frozen=True)
class AggregationResult:
    tracts: gpd.GeoDataFrame
    assigned_arrests: int
    unmatched_arrests: int


# 1. Read the three source files
def load_arrests(
    path: Path, year: int = ANALYSIS_YEAR, chunksize: int = 500_000
) -> pd.DataFrame:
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


# 2. Count arrests in each census tract and join the ACS variables
def aggregate_arrests_by_tract(
    tracts: gpd.GeoDataFrame, arrests: pd.DataFrame
) -> AggregationResult:
    arrest_points = gpd.GeoDataFrame(
        arrests.copy(),
        geometry=gpd.points_from_xy(arrests["longitude"], arrests["latitude"]),
        crs="EPSG:4326",
    )
    if tracts.crs != arrest_points.crs:
        arrest_points = arrest_points.to_crs(tracts.crs)

    matched_points = gpd.sjoin(
        arrest_points,
        tracts[["geoid", "geometry"]],
        how="left",
        predicate="within",
    )
    counts = matched_points["geoid"].value_counts()
    result = tracts.copy()
    result["arrest_count"] = result["geoid"].map(counts).fillna(0).astype(int)
    assigned = int(matched_points["geoid"].notna().sum())
    return AggregationResult(
        tracts=result,
        assigned_arrests=assigned,
        unmatched_arrests=int(len(matched_points) - assigned),
    )


def merge_tracts_with_acs(
    tracts: gpd.GeoDataFrame, acs: pd.DataFrame
) -> gpd.GeoDataFrame:
    selected = acs[["geoid", *ACS_FEATURES]].copy()
    merged = tracts.merge(
        selected,
        on="geoid",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    merged["acs_matched"] = merged.pop("_merge").eq("both")
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=tracts.crs)


# 3. Calculate Local Gi* using neighboring census tracts
def build_queen_weights(tracts: gpd.GeoDataFrame) -> W:
    tract_ids = tracts["geoid"].astype(str).tolist()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weights = Queen.from_dataframe(
            tracts, ids=tract_ids, silence_warnings=True
        )

    # A small number of island tracts have no touching neighbor. Connect each
    # island to its nearest tract so that every row receives a Gi* value.
    if weights.islands:
        projected = tracts.to_crs("EPSG:3857") if tracts.crs.is_geographic else tracts
        centroids = projected.geometry.centroid
        coordinates = np.column_stack([centroids.x, centroids.y])
        distances = cdist(coordinates, coordinates)
        np.fill_diagonal(distances, np.inf)
        id_positions = {
            tract_id: position for position, tract_id in enumerate(tract_ids)
        }
        neighbors = {
            tract_id: list(values)
            for tract_id, values in weights.neighbors.items()
        }
        for island in weights.islands:
            position = id_positions[island]
            nearest = tract_ids[int(np.argmin(distances[position]))]
            neighbors[island].append(nearest)
            if island not in neighbors[nearest]:
                neighbors[nearest].append(island)
        weights = W(neighbors, id_order=tract_ids, silence_warnings=True)

    weights.transform = "R"
    return weights


def compute_local_g(
    tracts: gpd.GeoDataFrame,
    value_column: str = "arrest_count",
    permutations: int = 99,
    seed: int = RANDOM_SEED,
) -> gpd.GeoDataFrame:
    weights = build_queen_weights(tracts)
    values = (
        tracts.set_index("geoid")
        .loc[weights.id_order, value_column]
        .to_numpy(float)
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Gi\* requested")
        warnings.filterwarnings(
            "ignore", message="The weights matrix is not fully connected"
        )
        statistic = G_Local(
            values,
            weights,
            transform="R",
            permutations=permutations,
            star=True,
            seed=seed,
            n_jobs=1,
            keep_simulations=False,
        )

    zscores = np.nan_to_num(statistic.Zs, nan=0.0, posinf=0.0, neginf=0.0)
    scores = dict(zip(weights.id_order, zscores, strict=True))
    result = tracts.copy()
    result["gi_zscore"] = result["geoid"].map(scores).astype(float)
    result["hotspot_label"] = (result["gi_zscore"] > 1.96).astype(int)
    return result


# 4. Keep eligible tracts and log-transform the three skewed variables
def prepare_modeling_frame(source: pd.DataFrame) -> pd.DataFrame:
    required = {"total_population", "acs_matched", *ACS_FEATURES}
    missing = sorted(required - set(source.columns))
    if missing:
        raise ValueError(f"Modeling frame is missing required columns: {missing}")

    model_data = source.loc[
        source["acs_matched"] & source["total_population"].gt(0)
    ].copy()
    for original, transformed in LOG_FEATURES.items():
        model_data[transformed] = np.log1p(model_data[original].clip(lower=0))
    return model_data.reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the census-tract data used by the models."
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=99,
        help="Number of Local Gi* random permutations (default: 99).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    PREPARED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    arrests = load_arrests(ARREST_FILE)
    tracts = load_tracts(TRACT_FILE)
    acs = load_acs(ACS_FILE)

    arrest_totals = aggregate_arrests_by_tract(tracts, arrests)
    tract_data = merge_tracts_with_acs(arrest_totals.tracts, acs)
    tract_data = compute_local_g(tract_data, permutations=args.permutations)
    model_data = prepare_modeling_frame(tract_data)

    tract_data.to_parquet(PREPARED_DATA_DIR / "tract_data.parquet", index=False)
    model_data.to_parquet(PREPARED_DATA_DIR / "modeling_input.parquet", index=False)

    data_summary = {
        "analysis_year": ANALYSIS_YEAR,
        "valid_arrests_loaded": len(arrests),
        "assigned_arrests": arrest_totals.assigned_arrests,
        "unmatched_arrests": arrest_totals.unmatched_arrests,
        "assignment_rate": arrest_totals.assigned_arrests / len(arrests),
        "census_tracts": len(tract_data),
        "acs_matched_tracts": int(tract_data["acs_matched"].sum()),
        "modeling_tracts": len(model_data),
        "hotspot_tracts": int(model_data["hotspot_label"].sum()),
    }
    (PREPARED_DATA_DIR / "data_summary.json").write_text(
        json.dumps(data_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(data_summary, indent=2))


if __name__ == "__main__":
    main()
