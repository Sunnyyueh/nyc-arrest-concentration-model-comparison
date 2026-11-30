from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ProjectPaths:
    arrests: Path
    tracts: Path
    acs: Path
    artifacts: Path


@dataclass(frozen=True)
class ProjectConfig:
    analysis_year: int
    seed: int
    paths: ProjectPaths


def load_config(path: Path) -> ProjectConfig:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    source_root = (path.parent / raw["source_root"]).resolve()
    output_root = (path.parent / raw["output_root"]).resolve()
    paths = raw["paths"]
    return ProjectConfig(
        analysis_year=int(raw["analysis_year"]),
        seed=int(raw["seed"]),
        paths=ProjectPaths(
            arrests=(source_root / paths["arrests"]).resolve(),
            tracts=(source_root / paths["tracts"]).resolve(),
            acs=(source_root / paths["acs"]).resolve(),
            artifacts=(output_root / paths["artifacts"]).resolve(),
        ),
    )

