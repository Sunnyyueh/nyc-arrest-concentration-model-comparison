#!/usr/bin/env python3
"""Build the tract-level dataset used by the model comparison."""

import argparse
import json
from pathlib import Path

from nyc_arrest_project.config import load_config
from nyc_arrest_project.data import (
    aggregate_arrests_by_tract,
    load_acs,
    load_arrests,
    load_tracts,
    merge_tracts_with_acs,
)
from nyc_arrest_project.features import prepare_modeling_frame
from nyc_arrest_project.spatial import compute_local_g


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the census-tract dataset for the NYC arrest analysis."
    )
    parser.add_argument("--config", type=Path, default=Path("config/project.yaml"))
    parser.add_argument("--permutations", type=int, default=99)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_dir = config.paths.artifacts / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    arrest_records = load_arrests(config.paths.arrests, config.analysis_year)
    tract_boundaries = load_tracts(config.paths.tracts)
    acs_data = load_acs(config.paths.acs)

    arrest_totals = aggregate_arrests_by_tract(tract_boundaries, arrest_records)
    tract_data = merge_tracts_with_acs(arrest_totals.tracts, acs_data)
    tract_data = compute_local_g(
        tract_data,
        permutations=args.permutations,
        seed=config.seed,
    )
    model_data = prepare_modeling_frame(tract_data)

    tract_data.to_parquet(data_dir / "tract_data.parquet", index=False)
    model_data.to_parquet(data_dir / "modeling_input.parquet", index=False)

    data_summary = {
        "analysis_year": config.analysis_year,
        "valid_arrests_loaded": len(arrest_records),
        "assigned_arrests": arrest_totals.assigned_arrests,
        "unmatched_arrests": arrest_totals.unmatched_arrests,
        "assignment_rate": arrest_totals.assigned_arrests / len(arrest_records),
        "census_tracts": len(tract_data),
        "acs_matched_tracts": int(tract_data["acs_matched"].sum()),
        "modeling_tracts": len(model_data),
        "hotspot_tracts": int(model_data["hotspot_label"].sum()),
    }
    (data_dir / "data_summary.json").write_text(
        json.dumps(data_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(data_summary, indent=2))


if __name__ == "__main__":
    main()
