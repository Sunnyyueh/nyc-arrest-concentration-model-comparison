# NYC Arrest Hotspot Final Project Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible Python project and English final report that use 2020–2024 ACS tract characteristics to explain and predict 2025 NYC arrest Gi* concentrations with course-taught statistical-learning models.

**Architecture:** A configuration-driven package loads and validates raw data, creates tract-level spatial targets, builds leakage-safe sklearn pipelines, evaluates models with nested NTA-grouped cross-validation, and writes machine-readable artifacts consumed by plotting and LaTeX report code. Core logic lives in small `src/monroe_ml/` modules; scripts only orchestrate those modules.

**Tech Stack:** Python 3.12, pandas, GeoPandas, Shapely, PySAL (`libpysal`, `esda`), NumPy, SciPy, scikit-learn, statsmodels, PyYAML, Matplotlib, Seaborn, pytest, Ruff, and LaTeX.

## Global Constraints

- Follow `docs/superpowers/specs/2026-11-18-nyc-arrest-hotspot-final-project-design.md` exactly.
- Preserve `GEOID` as 11-character text and use it only as a join key.
- Use calendar-year 2025 arrests and 2020–2024 ACS five-year estimates.
- Keep all preprocessing, selection, PCA, and tuning inside training folds.
- Use seed `42` and `n_jobs=1` for permutation-based spatial statistics; parallel model searches may use `n_jobs=-1`.
- Treat count-based Queen Gi* as primary; rate-based and 8-nearest-neighbor Gi* are sensitivity analyses.
- Use NTA-grouped nested cross-validation for headline metrics; random K-fold is diagnostic only.
- Do not use individual race, sex, or age fields as model predictors.
- Do not commit large raw CSVs, source PDFs, rendered temporary pages, or generated caches.
- Use “arrest concentration,” never “crime rate,” for the primary outcome.

---

## Planned File Map

| Path | Responsibility |
|---|---|
| `.gitignore` | Exclude source-scale data, temporary renders, caches, and local environments |
| `pyproject.toml` | Package metadata, dependencies, pytest, and Ruff settings |
| `config/project.yaml` | Paths, year, seeds, spatial settings, CV folds, model grids |
| `src/monroe_ml/config.py` | Typed configuration loading and path resolution |
| `src/monroe_ml/data.py` | Chunked arrest loading, tract/ACS loading, schema validation |
| `src/monroe_ml/spatial.py` | Point aggregation, spatial weights, Gi*, and rate targets |
| `src/monroe_ml/features.py` | Modeling cohort, engineered columns, sklearn preprocessors |
| `src/monroe_ml/models.py` | Baselines, OLS, BIC selection, regularization, PCR, logistic specs |
| `src/monroe_ml/evaluation.py` | Nested grouped CV, thresholds, metrics, OOF predictions |
| `src/monroe_ml/diagnostics.py` | OLS diagnostics, coefficient stability, residual Moran's I |
| `src/monroe_ml/clustering.py` | K-Means/GMM selection and profile summaries |
| `src/monroe_ml/visualization.py` | Required maps, diagnostic plots, and result tables |
| `src/monroe_ml/experiment.py` | End-to-end orchestration and artifact manifests |
| `scripts/*.py` | Thin command-line entry points |
| `tests/*.py` | Unit, leakage, spatial, evaluation, and integration tests |
| `report/` | English LaTeX report, bibliography, and generated asset links |

---

### Task 1: Establish the Reproducible Project Foundation

**Files:**
- Create: `.gitignore`
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `config/project.yaml`
- Create: `src/monroe_ml/__init__.py`
- Create: `src/monroe_ml/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: repository root and `config/project.yaml`
- Produces: `ProjectConfig`, `load_config(path: Path) -> ProjectConfig`, and resolved project paths for every later task

- [ ] **Step 1: Write the failing configuration test**

```python
# tests/test_config.py
from pathlib import Path

from monroe_ml.config import load_config


def test_load_config_resolves_paths_and_seed(tmp_path: Path) -> None:
    cfg_path = tmp_path / "project.yaml"
    cfg_path.write_text(
        "project_root: .\n"
        "seed: 42\n"
        "analysis_year: 2025\n"
        "paths:\n"
        "  arrests: arrests.csv\n"
        "  tracts: tracts.csv\n"
        "  acs: acs.csv\n"
        "  artifacts: artifacts\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.seed == 42
    assert cfg.analysis_year == 2025
    assert cfg.paths.arrests == (tmp_path / "arrests.csv").resolve()
```

- [ ] **Step 2: Run the test and confirm the module is missing**

Run: `pytest tests/test_config.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'monroe_ml'`.

- [ ] **Step 3: Create package metadata and dependency groups**

```toml
# pyproject.toml
[build-system]
requires = ["setuptools>=70", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "monroe-ml"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = [
  "pandas>=2.2", "numpy>=1.26", "scipy>=1.13",
  "geopandas>=1.0", "shapely>=2.0", "pyproj>=3.6",
  "libpysal>=4.12", "esda>=2.6", "scikit-learn>=1.5",
  "statsmodels>=0.14", "pyyaml>=6.0", "pyarrow>=17",
  "matplotlib>=3.9", "seaborn>=0.13", "joblib>=1.4"
]

[project.optional-dependencies]
dev = ["pytest>=8.3", "pytest-cov>=5.0", "ruff>=0.7", "jupyter>=1.1"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra"

[tool.ruff]
line-length = 100
target-version = "py312"
```

- [ ] **Step 4: Implement typed configuration loading**

```python
# src/monroe_ml/config.py
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathConfig:
    arrests: Path
    tracts: Path
    acs: Path
    artifacts: Path


@dataclass(frozen=True)
class ProjectConfig:
    project_root: Path
    seed: int
    analysis_year: int
    paths: PathConfig
    raw: dict[str, Any]


def load_config(path: Path) -> ProjectConfig:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root_value = Path(raw.get("project_root", "."))
    root = (path.parent / root_value).resolve() if not root_value.is_absolute() else root_value
    paths = raw["paths"]
    resolve = lambda value: (root / value).resolve()
    return ProjectConfig(
        project_root=root,
        seed=int(raw["seed"]),
        analysis_year=int(raw["analysis_year"]),
        paths=PathConfig(
            arrests=resolve(paths["arrests"]),
            tracts=resolve(paths["tracts"]),
            acs=resolve(paths["acs"]),
            artifacts=resolve(paths["artifacts"]),
        ),
        raw=raw,
    )
```

- [ ] **Step 5: Add the exact project configuration**

```yaml
# config/project.yaml
project_root: ..
seed: 42
analysis_year: 2025
paths:
  arrests: NYPD_Arrests_Data_(Historic)_20261116.csv
  tracts: 2020_Census_Tracts_20261116.csv
  acs: outputs/acs_2020_2024_nyc_20261118/acs_2020_2024_nyc_tract_features.csv
  artifacts: artifacts
spatial:
  source_crs: EPSG:4326
  distance_crs: EPSG:2263
  permutations: 999
  knn_k: 8
  minimum_join_rate: 0.995
cv:
  outer_folds: 5
  inner_folds: 4
```

- [ ] **Step 6: Ignore only local-scale and generated files**

```gitignore
# .gitignore
.venv/
__pycache__/
.pytest_cache/
.ruff_cache/
*.pyc
.DS_Store
.codex-work/
tmp/
NYPD_Arrests_Data_(Historic)_20261116.csv
2020_Census_Tracts_20261116.csv
Final Project_Sunny.pdf
artifacts/
report/build/
```

- [ ] **Step 7: Create the initial reproduction guide**

```markdown
# NYC Arrest Hotspot Statistical Learning Project

This repository uses 2020–2024 ACS census-tract characteristics to explain and
predict 2025 New York City arrest concentrations. The primary target is a
count-based local Getis–Ord Gi* z-score; the report treats arrests as police
activity records, not as a direct measure of all crime.

## Source files

Place these files at the repository root before running the pipeline:

- `NYPD_Arrests_Data_(Historic)_20261116.csv`
- `2020_Census_Tracts_20261116.csv`

The prepared ACS feature file is read from
`outputs/acs_2020_2024_nyc_20261118/acs_2020_2024_nyc_tract_features.csv`.

The full design is in
`docs/superpowers/specs/2026-11-18-nyc-arrest-hotspot-final-project-design.md`.
```

- [ ] **Step 8: Install and verify the foundation**

Run: `python -m pip install -e '.[dev]' && pytest tests/test_config.py -v && ruff check src tests`  
Expected: configuration test PASS and Ruff reports no errors.

- [ ] **Step 9: Commit the foundation**

```bash
git add .gitignore pyproject.toml README.md config src/monroe_ml/__init__.py src/monroe_ml/config.py tests/test_config.py
git commit -m "build: establish reproducible project foundation"
```

---

### Task 2: Load and Validate Arrest, Tract, and ACS Data

**Files:**
- Create: `src/monroe_ml/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: paths from `ProjectConfig`
- Produces: `load_arrests_2025`, `load_tracts`, `load_acs`, and `DataAudit`

- [ ] **Step 1: Write tests for year filtering, GEOID text, and invalid ACS ranges**

```python
# tests/test_data.py
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from monroe_ml.data import (
    DataAudit, build_data_audit, join_tracts_acs, load_arrests_2025, validate_acs,
)


def test_load_arrests_filters_2025_and_preserves_coordinates(tmp_path) -> None:
    path = tmp_path / "arrests.csv"
    pd.DataFrame({
        "ARREST_DATE": ["12/31/2025", "01/01/2024"],
        "Latitude": [40.7, 40.7],
        "Longitude": [-73.9, -73.9],
    }).to_csv(path, index=False)
    result = load_arrests_2025(path, expected_count=None, chunksize=1)
    assert len(result) == 1
    assert result.iloc[0]["ARREST_DATE"].year == 2025


def test_validate_acs_rejects_out_of_range_percentage() -> None:
    frame = pd.DataFrame({
        "GEOID": ["36061000100"], "total_population": [100],
        "poverty_rate_pct": [101.0], "gini_index": [0.4],
    })
    with pytest.raises(ValueError, match="poverty_rate_pct"):
        validate_acs(frame)
```

- [ ] **Step 2: Run the tests and confirm missing functions**

Run: `pytest tests/test_data.py -v`  
Expected: FAIL during import from `monroe_ml.data`.

- [ ] **Step 3: Implement chunked arrests loading and coordinate validation**

```python
# src/monroe_ml/data.py
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import pandas as pd

ARREST_COLUMNS = ["ARREST_DATE", "Latitude", "Longitude"]


@dataclass(frozen=True)
class DataAudit:
    arrests_2025: int
    unique_geoids: int
    zero_population_tracts: int
    tracts_with_missing_features: int


def load_arrests_2025(
    path: Path, expected_count: int | None = 278_953, chunksize: int = 500_000
) -> pd.DataFrame:
    kept: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=ARREST_COLUMNS, chunksize=chunksize):
        chunk["ARREST_DATE"] = pd.to_datetime(chunk["ARREST_DATE"], errors="coerce")
        chunk = chunk.loc[chunk["ARREST_DATE"].dt.year.eq(2025)].copy()
        valid = chunk["Longitude"].between(-74.30, -73.65) & chunk["Latitude"].between(40.45, 40.95)
        if not valid.all():
            raise ValueError(f"Invalid 2025 coordinates: {(~valid).sum()}")
        kept.append(chunk)
    result = pd.concat(kept, ignore_index=True)
    if expected_count is not None and len(result) != expected_count:
        raise ValueError(f"Expected {expected_count} 2025 arrests, found {len(result)}")
    return result
```

- [ ] **Step 4: Implement tract and ACS loaders with schema and range checks**

```python
FEATURES = [
    "total_population", "median_age_years", "median_household_income_usd",
    "unemployment_rate_pct", "poverty_rate_pct", "bachelors_or_higher_pct",
    "foreign_born_pct", "public_transit_commute_pct", "housing_vacancy_pct",
    "renter_occupied_pct", "no_vehicle_available_pct", "median_gross_rent_usd",
    "gini_index",
]
PERCENT_FEATURES = [name for name in FEATURES if name.endswith("_pct")]


def _validate_geoids(frame: pd.DataFrame) -> None:
    if frame["GEOID"].duplicated().any():
        raise ValueError("Duplicate GEOID")
    if not frame["GEOID"].str.fullmatch(r"\d{11}").all():
        raise ValueError("Malformed GEOID")


def load_tracts(path: Path) -> gpd.GeoDataFrame:
    frame = pd.read_csv(path, dtype={"GEOID": "string"})
    required = {"the_geom", "GEOID", "BoroName", "NTAName"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing tract columns: {sorted(missing)}")
    _validate_geoids(frame)
    geometry = gpd.GeoSeries.from_wkt(frame.pop("the_geom"), crs="EPSG:4326")
    return gpd.GeoDataFrame(frame, geometry=geometry, crs="EPSG:4326")


def validate_acs(frame: pd.DataFrame) -> None:
    _validate_geoids(frame)
    for name in PERCENT_FEATURES:
        if name not in frame:
            continue
        invalid = frame[name].dropna().between(0, 100, inclusive="both").eq(False)
        if invalid.any():
            raise ValueError(f"Invalid range for {name}")
    if "gini_index" in frame and not frame["gini_index"].dropna().between(0, 1).all():
        raise ValueError("Invalid range for gini_index")
    for name in ["total_population", "median_household_income_usd", "median_gross_rent_usd"]:
        if name in frame and frame[name].dropna().lt(0).any():
            raise ValueError(f"Negative values in {name}")


def load_acs(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"GEOID": "string"})
    required = {"GEOID", "borough", "nta_name", *FEATURES}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing ACS columns: {sorted(missing)}")
    validate_acs(frame)
    return frame


def join_tracts_acs(tracts: gpd.GeoDataFrame, acs: pd.DataFrame) -> gpd.GeoDataFrame:
    tract_ids, acs_ids = set(tracts["GEOID"]), set(acs["GEOID"])
    if tract_ids != acs_ids:
        raise ValueError(
            f"GEOID mismatch: tract_only={len(tract_ids - acs_ids)}, "
            f"acs_only={len(acs_ids - tract_ids)}"
        )
    return tracts[["GEOID", "geometry"]].merge(
        acs, on="GEOID", how="inner", validate="one_to_one"
    )


def build_data_audit(arrests: pd.DataFrame, acs: pd.DataFrame) -> DataAudit:
    audit = DataAudit(
        arrests_2025=len(arrests),
        unique_geoids=acs["GEOID"].nunique(),
        zero_population_tracts=int(acs["total_population"].eq(0).sum()),
        tracts_with_missing_features=int(acs["acs_missing_feature_count"].gt(0).sum()),
    )
    expected = DataAudit(278_953, 2_325, 82, 155)
    if audit != expected:
        raise ValueError(f"Source audit changed: expected={expected}, observed={audit}")
    return audit
```

- [ ] **Step 5: Add exact source-audit and GEOID-set tests**

```python
def test_join_tracts_acs_rejects_different_geoid_sets() -> None:
    tracts = gpd.GeoDataFrame(
        {"GEOID": ["00000000001"]}, geometry=[Point(0, 0)], crs="EPSG:4326"
    )
    acs = pd.DataFrame({"GEOID": ["00000000002"]})
    with pytest.raises(ValueError, match="GEOID mismatch"):
        join_tracts_acs(tracts, acs)


def test_build_data_audit_accepts_documented_counts() -> None:
    arrests = pd.DataFrame(index=range(278_953))
    acs = pd.DataFrame({
        "GEOID": [f"{i:011d}" for i in range(2_325)],
        "total_population": [0] * 82 + [1] * (2_325 - 82),
        "acs_missing_feature_count": [1] * 155 + [0] * (2_325 - 155),
    })
    audit = build_data_audit(arrests, acs)
    assert audit == DataAudit(278_953, 2_325, 82, 155)
```

- [ ] **Step 6: Run focused and full tests**

Run: `pytest tests/test_data.py -v && pytest -q`  
Expected: all tests PASS.

- [ ] **Step 7: Commit the validated loaders**

```bash
git add src/monroe_ml/data.py tests/test_data.py
git commit -m "feat: add validated tract and arrest data loaders"
```

---

### Task 3: Build Tract Arrest Counts, Spatial Weights, and Gi* Targets

**Files:**
- Create: `src/monroe_ml/spatial.py`
- Test: `tests/test_spatial.py`

**Interfaces:**
- Consumes: 2025 arrest rows, tract GeoDataFrame, ACS population
- Produces: `aggregate_arrests_to_tracts`, `build_queen_weights`, `build_knn_weights`, `compute_gistar`, and `compute_rate`

- [ ] **Step 1: Write toy-geometry tests for aggregation, islands, and zero population**

```python
# tests/test_spatial.py
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point, box

from monroe_ml.spatial import aggregate_arrests_to_tracts, compute_rate


def test_aggregate_keeps_zero_count_tracts() -> None:
    tracts = gpd.GeoDataFrame(
        {"GEOID": ["00000000001", "00000000002"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs="EPSG:4326",
    )
    arrests = gpd.GeoDataFrame(
        {"event": [1]}, geometry=[Point(0.5, 0.5)], crs="EPSG:4326"
    )
    result, audit = aggregate_arrests_to_tracts(arrests, tracts, minimum_join_rate=0.99)
    assert result["arrest_count_2025"].tolist() == [1, 0]
    assert audit.matched == 1


def test_compute_rate_returns_nan_for_zero_population() -> None:
    rate = compute_rate(pd.Series([10, 2]), pd.Series([1000, 0]))
    assert rate.iloc[0] == 10.0
    assert np.isnan(rate.iloc[1])
```

- [ ] **Step 2: Run tests and confirm failure**

Run: `pytest tests/test_spatial.py -v`  
Expected: FAIL during import from `monroe_ml.spatial`.

- [ ] **Step 3: Implement point creation and tract aggregation with an auditable join**

```python
# src/monroe_ml/spatial.py
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
from esda.getisord import G_Local
from libpysal.weights import KNN, Queen, W


@dataclass(frozen=True)
class SpatialJoinAudit:
    total: int
    matched: int
    unmatched: int
    match_rate: float


def arrests_to_points(frame: pd.DataFrame) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        frame.copy(),
        geometry=gpd.points_from_xy(frame["Longitude"], frame["Latitude"]),
        crs="EPSG:4326",
    )


def aggregate_arrests_to_tracts(arrests, tracts, minimum_join_rate=0.995):
    joined = gpd.sjoin(arrests, tracts[["GEOID", "geometry"]], predicate="within", how="left")
    matched = int(joined["GEOID"].notna().sum())
    audit = SpatialJoinAudit(len(joined), matched, len(joined) - matched, matched / len(joined))
    if audit.match_rate < minimum_join_rate:
        raise ValueError(f"Spatial join rate {audit.match_rate:.4f} is below {minimum_join_rate:.4f}")
    counts = joined.dropna(subset=["GEOID"]).groupby("GEOID").size().rename("arrest_count_2025")
    result = tracts.merge(counts, on="GEOID", how="left")
    result["arrest_count_2025"] = result["arrest_count_2025"].fillna(0).astype(int)
    result["spatial_id"] = np.arange(len(result), dtype=int)
    if result["arrest_count_2025"].sum() != matched:
        raise AssertionError("Aggregated tract counts do not equal matched arrests")
    return result, audit
```

- [ ] **Step 4: Implement Queen weights with deterministic island repair and KNN weights**

```python
def build_queen_weights(tracts: gpd.GeoDataFrame) -> tuple[W, int]:
    ordered = tracts.reset_index(drop=True)
    queen = Queen.from_dataframe(ordered, use_index=False)
    island_count = len(queen.islands)
    if island_count:
        projected = ordered.to_crs("EPSG:2263")
        nearest = KNN.from_dataframe(projected, k=1, use_index=False)
        neighbors = {i: list(js) for i, js in queen.neighbors.items()}
        weights = {i: list(ws) for i, ws in queen.weights.items()}
        for island in queen.islands:
            neighbor = nearest.neighbors[island][0]
            neighbors[island] = [neighbor]
            weights[island] = [1.0]
            if island not in neighbors[neighbor]:
                neighbors[neighbor].append(island)
                weights[neighbor].append(1.0)
        queen = W(neighbors, weights)
    queen.transform = "R"
    if queen.islands:
        raise ValueError(f"Unhandled islands: {queen.islands}")
    return queen, island_count


def build_knn_weights(tracts: gpd.GeoDataFrame, k: int = 8) -> W:
    weights = KNN.from_dataframe(tracts.to_crs("EPSG:2263"), k=k, use_index=False)
    weights.transform = "R"
    return weights
```

- [ ] **Step 5: Implement reproducible Gi* and population-rate targets**

```python
def compute_gistar(values: pd.Series, weights: W, permutations: int = 999, seed: int = 42):
    statistic = G_Local(
        values.to_numpy(dtype=float), weights, transform="R", star=True,
        permutations=permutations, n_jobs=1, keep_simulations=False, seed=seed,
    )
    return pd.DataFrame({
        "gistar_z": statistic.Zs,
        "gistar_p_perm": statistic.p_sim,
        "hotspot_95": statistic.Zs > 1.96,
    }, index=values.index)


def compute_rate(counts: pd.Series, population: pd.Series) -> pd.Series:
    denominator = population.where(population.gt(0))
    return 1000.0 * counts / denominator
```

- [ ] **Step 6: Add deterministic target tests and run the suite**

Run: `pytest tests/test_spatial.py -v && pytest -q`  
Expected: toy aggregation, rate handling, island repair, and repeat-seed Gi* tests PASS.

- [ ] **Step 7: Commit target construction**

```bash
git add src/monroe_ml/spatial.py tests/test_spatial.py
git commit -m "feat: construct tract-level spatial arrest targets"
```

---

### Task 4: Build the Modeling Cohort and Leakage-Safe Preprocessors

**Files:**
- Create: `src/monroe_ml/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: tract targets joined to ACS features
- Produces: `build_modeling_frame`, `make_linear_preprocessor`, `make_pcr_preprocessor`, feature-name constants

- [ ] **Step 1: Write cohort and train-only-imputation tests**

```python
# tests/test_features.py
import numpy as np
import pandas as pd

from monroe_ml.features import build_modeling_frame, make_linear_preprocessor


def test_modeling_frame_excludes_zero_population_and_builds_unique_group() -> None:
    frame = pd.DataFrame({
        "GEOID": ["00000000001", "00000000002"],
        "total_population": [100, 0], "nta_name": [None, "NTA"],
        "median_household_income_usd": [50_000.0, np.nan],
        "median_gross_rent_usd": [1_500.0, np.nan],
        "median_age_years": [30.0, np.nan], "borough": ["Bronx", "Bronx"],
        "gistar_z": [1.0, 2.0], "hotspot_95": [False, True],
    })
    result = build_modeling_frame(frame)
    assert result["GEOID"].tolist() == ["00000000001"]
    assert result.iloc[0]["cv_group"] == "UNASSIGNED_00000000001"


def test_numeric_imputer_uses_training_median_only() -> None:
    train = pd.DataFrame({"median_age_years": [20.0, 40.0, np.nan], "borough": ["A", "A", "B"]})
    prep = make_linear_preprocessor(["median_age_years"], ["borough"])
    prep.fit(train)
    imputer = prep.named_transformers_["numeric"].named_steps["imputer"]
    assert imputer.statistics_[0] == 30.0
```

- [ ] **Step 2: Run tests and confirm failure**

Run: `pytest tests/test_features.py -v`  
Expected: FAIL during import from `monroe_ml.features`.

- [ ] **Step 3: Implement deterministic engineered features and cohort rules**

```python
# src/monroe_ml/features.py
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_LOG_FEATURES = [
    "total_population", "median_household_income_usd", "median_gross_rent_usd"
]
NUMERIC_FEATURES = [
    "log_total_population", "median_age_years", "log_median_household_income_usd",
    "unemployment_rate_pct", "poverty_rate_pct", "bachelors_or_higher_pct",
    "foreign_born_pct", "public_transit_commute_pct", "housing_vacancy_pct",
    "renter_occupied_pct", "no_vehicle_available_pct", "log_median_gross_rent_usd",
    "gini_index",
]
CATEGORICAL_FEATURES = ["borough"]


def build_modeling_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.loc[frame["total_population"].gt(0)].copy()
    result["cv_group"] = result["nta_name"].where(
        result["nta_name"].notna(), "UNASSIGNED_" + result["GEOID"]
    )
    for source in RAW_LOG_FEATURES:
        result[f"log_{source}"] = np.log1p(result[source])
    return result.reset_index(drop=True)
```

- [ ] **Step 4: Implement linear and PCR preprocessors with pandas output**

```python
def make_linear_preprocessor(numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    transformer = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("borough", categorical_pipe, categorical),
    ], verbose_feature_names_out=True)
    return transformer.set_output(transform="pandas")


def make_pcr_preprocessor(numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("pca", PCA(random_state=42)),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("borough", categorical_pipe, categorical),
    ]).set_output(transform="pandas")
```

- [ ] **Step 5: Run all feature tests and commit**

Run: `pytest tests/test_features.py -v && pytest -q`  
Expected: cohort, group, transformation, and train-only imputation tests PASS.

```bash
git add src/monroe_ml/features.py tests/test_features.py
git commit -m "feat: add leakage-safe feature pipelines"
```

---

### Task 5: Define Regression Models and Forward-BIC Selection

**Files:**
- Create: `src/monroe_ml/models.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Consumes: sklearn preprocessors and training matrices
- Produces: `ForwardBICRegressor`, `ModelSpec`, `regression_specs`, and `logistic_spec`

- [ ] **Step 1: Write tests for model families and BIC selection**

```python
# tests/test_models.py
import numpy as np
import pandas as pd

from monroe_ml.models import ForwardBICRegressor, regression_specs


def test_regression_specs_include_required_models() -> None:
    assert set(regression_specs()) == {
        "mean", "ols", "forward_bic", "ridge", "lasso", "elastic_net", "pcr"
    }


def test_forward_bic_selects_strong_signal() -> None:
    rng = np.random.default_rng(42)
    x1 = rng.normal(size=200)
    x2 = rng.normal(size=200)
    X = pd.DataFrame({"numeric__x1": x1, "numeric__x2": x2})
    y = 5.0 * x1 + rng.normal(scale=0.2, size=200)
    model = ForwardBICRegressor().fit(X, y)
    assert "numeric__x1" in model.selected_features_
```

- [ ] **Step 2: Run tests and confirm failure**

Run: `pytest tests/test_models.py -v`  
Expected: FAIL during import from `monroe_ml.models`.

- [ ] **Step 3: Implement the sklearn-compatible BIC estimator**

```python
# src/monroe_ml/models.py
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import BaseEstimator, RegressorMixin


class ForwardBICRegressor(RegressorMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y):
        frame = pd.DataFrame(X).copy()
        fixed = [c for c in frame.columns if "borough__" in str(c)]
        candidates = [c for c in frame.columns if c not in fixed]
        selected = list(fixed)
        base = sm.OLS(y, sm.add_constant(frame[selected], has_constant="add")).fit()
        best_bic = base.bic
        while candidates:
            trials = []
            for candidate in candidates:
                columns = selected + [candidate]
                fit = sm.OLS(y, sm.add_constant(frame[columns], has_constant="add")).fit()
                trials.append((fit.bic, candidate))
            candidate_bic, candidate = min(trials)
            if candidate_bic >= best_bic:
                break
            best_bic = candidate_bic
            selected.append(candidate)
            candidates.remove(candidate)
        self.selected_features_ = selected
        self.model_ = sm.OLS(
            y, sm.add_constant(frame[selected], has_constant="add")
        ).fit()
        return self

    def predict(self, X: pd.DataFrame):
        frame = pd.DataFrame(X)
        return self.model_.predict(
            sm.add_constant(frame[self.selected_features_], has_constant="add")
        )
```

- [ ] **Step 4: Define exact model pipelines and grids**

```python
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from monroe_ml.features import make_linear_preprocessor, make_pcr_preprocessor


@dataclass(frozen=True)
class ModelSpec:
    estimator: object
    param_grid: dict[str, list]


def regression_specs() -> dict[str, ModelSpec]:
    alphas_ridge = np.logspace(-4, 4, 40).tolist()
    alphas_sparse = np.logspace(-4, 1, 40).tolist()
    linear = make_linear_preprocessor()
    return {
        "mean": ModelSpec(DummyRegressor(strategy="mean"), {}),
        "ols": ModelSpec(Pipeline([("prep", linear), ("model", LinearRegression())]), {}),
        "forward_bic": ModelSpec(
            Pipeline([("prep", make_linear_preprocessor()), ("model", ForwardBICRegressor())]), {}
        ),
        "ridge": ModelSpec(
            Pipeline([("prep", make_linear_preprocessor()), ("model", Ridge())]),
            {"model__alpha": alphas_ridge},
        ),
        "lasso": ModelSpec(
            Pipeline([("prep", make_linear_preprocessor()), ("model", Lasso(max_iter=50_000))]),
            {"model__alpha": alphas_sparse},
        ),
        "elastic_net": ModelSpec(
            Pipeline([("prep", make_linear_preprocessor()),
                      ("model", ElasticNet(max_iter=50_000))]),
            {"model__alpha": alphas_sparse,
             "model__l1_ratio": [0.10, 0.25, 0.50, 0.75, 0.90]},
        ),
        "pcr": ModelSpec(
            Pipeline([("prep", make_pcr_preprocessor()), ("model", LinearRegression())]),
            {"prep__numeric__pca__n_components": [2, 4, 6, 8, 10, 12, 13]},
        ),
    }


def logistic_spec(class_weight=None) -> ModelSpec:
    return ModelSpec(
        Pipeline([
            ("prep", make_linear_preprocessor()),
            ("model", LogisticRegression(penalty="l2", solver="lbfgs", max_iter=10_000,
                                         class_weight=class_weight)),
        ]),
        {"model__C": np.logspace(-3, 3, 13).tolist()},
    )
```

- [ ] **Step 5: Run model tests and commit**

Run: `pytest tests/test_models.py -v && pytest -q`  
Expected: required model registry and synthetic BIC selection tests PASS.

```bash
git add src/monroe_ml/models.py tests/test_models.py
git commit -m "feat: define statistical learning model families"
```

---

### Task 6: Implement Nested NTA-Grouped Regression Evaluation

**Files:**
- Create: `src/monroe_ml/evaluation.py`
- Test: `tests/test_evaluation.py`

**Interfaces:**
- Consumes: model specs, predictors, continuous target, and NTA groups
- Produces: `EvaluationResult`, complete OOF predictions, fold metrics, best parameters, and fitted-fold metadata

- [ ] **Step 1: Write tests for disjoint groups and full OOF coverage**

```python
# tests/test_evaluation.py
import numpy as np
import pandas as pd

from monroe_ml.evaluation import evaluate_regression
from monroe_ml.models import ModelSpec
from sklearn.dummy import DummyRegressor


def test_grouped_evaluation_covers_each_row_once() -> None:
    X = pd.DataFrame({"x": np.arange(40, dtype=float)})
    y = pd.Series(np.arange(40, dtype=float))
    groups = pd.Series(np.repeat([f"g{i}" for i in range(10)], 4))
    specs = {"mean": ModelSpec(DummyRegressor(strategy="mean"), {})}
    result = evaluate_regression(X, y, groups, specs, outer_folds=5, inner_folds=4)
    assert result.predictions["row_id"].nunique() == 40
    for fold in result.group_audit:
        assert set(fold["train_groups"]).isdisjoint(fold["test_groups"])
```

- [ ] **Step 2: Run the test and confirm failure**

Run: `pytest tests/test_evaluation.py -v`  
Expected: FAIL because `evaluate_regression` does not exist.

- [ ] **Step 3: Implement metric helpers and result containers**

```python
# src/monroe_ml/evaluation.py
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold


@dataclass
class EvaluationResult:
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    best_params: pd.DataFrame
    group_audit: list[dict]


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
    }
```

- [ ] **Step 4: Implement nested grouped evaluation with identical outer folds**

```python
def evaluate_regression(X, y, groups, specs, outer_folds=5, inner_folds=4):
    outer = GroupKFold(n_splits=outer_folds)
    prediction_rows, metric_rows, parameter_rows, audit = [], [], [], []
    for fold_id, (train_idx, test_idx) in enumerate(outer.split(X, y, groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        g_train, g_test = groups.iloc[train_idx], groups.iloc[test_idx]
        audit.append({
            "fold": fold_id,
            "train_groups": sorted(g_train.unique().tolist()),
            "test_groups": sorted(g_test.unique().tolist()),
        })
        inner = GroupKFold(n_splits=inner_folds)
        inner_splits = list(inner.split(X_train, y_train, g_train))
        for model_name, spec in specs.items():
            estimator = clone(spec.estimator)
            if spec.param_grid:
                search = GridSearchCV(
                    estimator, spec.param_grid, scoring="neg_root_mean_squared_error",
                    cv=inner_splits, n_jobs=-1, refit=True,
                )
                search.fit(X_train, y_train, groups=g_train)
                fitted, params = search.best_estimator_, search.best_params_
            else:
                fitted, params = estimator.fit(X_train, y_train), {}
            pred = fitted.predict(X_test)
            prediction_rows.extend({
                "row_id": int(row_id), "fold": fold_id, "model": model_name,
                "observed": float(observed), "predicted": float(predicted),
            } for row_id, observed, predicted in zip(test_idx, y_test, pred))
            metric_rows.append({"fold": fold_id, "model": model_name,
                                **regression_metrics(y_test, pred)})
            parameter_rows.append({"fold": fold_id, "model": model_name, "params": params})
    return EvaluationResult(
        pd.DataFrame(prediction_rows), pd.DataFrame(metric_rows),
        pd.DataFrame(parameter_rows), audit,
    )
```

- [ ] **Step 5: Add a shuffled-KFold diagnostic function**

Use the same model registry and metrics with `KFold(n_splits=5, shuffle=True, random_state=42)`. Name every resulting column and artifact with the prefix `random_cv_diagnostic` so it cannot be mistaken for the headline grouped estimate.

```python
def assert_complete_oof(predictions: pd.DataFrame, n_rows: int, models: list[str]) -> None:
    counts = predictions.groupby("model")["row_id"].nunique()
    if counts.to_dict() != {model: n_rows for model in models}:
        raise AssertionError(f"Incomplete OOF predictions: {counts.to_dict()}")
```

- [ ] **Step 6: Run evaluation tests and commit**

Run: `pytest tests/test_evaluation.py -v && pytest -q`  
Expected: group-disjointness, OOF coverage, deterministic fold, and metric tests PASS.

```bash
git add src/monroe_ml/evaluation.py tests/test_evaluation.py
git commit -m "feat: add nested grouped regression evaluation"
```

---

### Task 7: Add Logistic Hotspot Evaluation and Calibration

**Files:**
- Modify: `src/monroe_ml/evaluation.py`
- Modify: `tests/test_evaluation.py`

**Interfaces:**
- Consumes: binary hotspot labels, NTA groups, logistic model spec
- Produces: grouped OOF probabilities, inner-selected thresholds, classification metrics, and calibration data

- [ ] **Step 1: Add a failing classification test**

```python
from sklearn.linear_model import LogisticRegression

from monroe_ml.evaluation import evaluate_classification
from monroe_ml.models import ModelSpec


def test_classification_returns_probabilities_and_thresholds() -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x": rng.normal(size=100)})
    y = pd.Series((X["x"] > 0.8).astype(int))
    groups = pd.Series(np.repeat([f"g{i}" for i in range(20)], 5))
    spec = ModelSpec(LogisticRegression(max_iter=10_000), {"C": [0.1, 1.0, 10.0]})
    result = evaluate_classification(X, y, groups, spec, 5, 4)
    assert result.predictions["probability"].between(0, 1).all()
    assert result.fold_metrics["pr_auc"].notna().all()
    assert result.best_params["threshold"].between(0, 1).all()
```

- [ ] **Step 2: Run the focused test and confirm failure**

Run: `pytest tests/test_evaluation.py::test_classification_returns_probabilities_and_thresholds -v`  
Expected: FAIL because classification evaluation is undefined.

- [ ] **Step 3: Implement classification metrics**

```python
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)


def choose_f1_threshold(y_true, probability) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])


def classification_metrics(y_true, probability, threshold) -> dict[str, float]:
    label = np.asarray(probability) >= threshold
    return {
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "precision": float(precision_score(y_true, label, zero_division=0)),
        "recall": float(recall_score(y_true, label, zero_division=0)),
        "f1": float(f1_score(y_true, label, zero_division=0)),
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, probability)),
    }
```

- [ ] **Step 4: Implement inner-only threshold selection**

For each outer fold, tune `C` by grouped inner `GridSearchCV(scoring="average_precision")`. Build `inner_splits = list(GroupKFold(4).split(X_train, y_train, g_train))`, pass that list to both grid search and `cross_val_predict`, and do not pass groups through the estimator. With the selected `C`, generate inner out-of-fold probabilities using `cross_val_predict(best_estimator, X_train, y_train, cv=inner_splits, method="predict_proba", n_jobs=-1)[:, 1]`, choose the F1 threshold from those probabilities, refit on all outer-training rows, and evaluate the untouched outer fold. Store the prevalence baseline and L2 logistic rows separately.

```python
@dataclass
class ClassificationResult:
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    best_params: pd.DataFrame
    confusion: np.ndarray
    calibration: pd.DataFrame
```

- [ ] **Step 5: Add unweighted and balanced-class sensitivity runs**

Run identical outer folds for `logistic_spec(class_weight=None)` and `logistic_spec(class_weight="balanced")`. Preserve raw probabilities and compute ten equal-frequency calibration bins from pooled OOF predictions.

- [ ] **Step 6: Run tests and commit**

Run: `pytest tests/test_evaluation.py -v && pytest -q`  
Expected: classification probability, threshold, metric, and group-isolation tests PASS.

```bash
git add src/monroe_ml/evaluation.py tests/test_evaluation.py
git commit -m "feat: evaluate hotspot classification and calibration"
```

---

### Task 8: Add Diagnostics, Stability Summaries, and Required Visualizations

**Files:**
- Create: `src/monroe_ml/diagnostics.py`
- Create: `src/monroe_ml/visualization.py`
- Test: `tests/test_diagnostics.py`
- Test: `tests/test_visualization.py`

**Interfaces:**
- Consumes: OOF predictions, fold estimators, tract geometry, and spatial weights
- Produces: residual Moran's I, coefficient/selection stability tables, diagnostic plots, and mapped errors

- [ ] **Step 1: Write failing diagnostic and plotting smoke tests**

```python
# tests/test_diagnostics.py
import numpy as np
from monroe_ml.diagnostics import summarize_fold_metrics


def test_metric_summary_has_mean_and_standard_deviation() -> None:
    rows = [{"model": "ols", "rmse": 1.0}, {"model": "ols", "rmse": 3.0}]
    result = summarize_fold_metrics(rows)
    assert result.loc["ols", ("rmse", "mean")] == 2.0
    assert np.isclose(result.loc["ols", ("rmse", "std")], np.sqrt(2.0))
```

```python
# tests/test_visualization.py
import matplotlib.pyplot as plt
import pandas as pd
from monroe_ml.visualization import plot_metric_comparison


def test_metric_plot_returns_figure() -> None:
    frame = pd.DataFrame({"model": ["ols", "ridge"], "rmse": [1.2, 1.0]})
    fig = plot_metric_comparison(frame, metric="rmse")
    assert isinstance(fig, plt.Figure)
```

- [ ] **Step 2: Run tests and confirm failure**

Run: `pytest tests/test_diagnostics.py tests/test_visualization.py -v`  
Expected: FAIL because both modules are missing.

- [ ] **Step 3: Implement diagnostic summaries and residual Moran's I**

```python
# src/monroe_ml/diagnostics.py
import numpy as np
import pandas as pd
from esda.moran import Moran
from libpysal.weights import w_subset


def summarize_fold_metrics(rows) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    metrics = [c for c in frame.columns if c not in {"model", "fold"}]
    return frame.groupby("model")[metrics].agg(["mean", "std"])


def residual_moran(observed, predicted, weights, weight_ids, permutations=999, seed=42):
    residual = observed - predicted
    aligned = w_subset(weights, weight_ids)
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        result = Moran(residual, aligned, permutations=permutations)
    finally:
        np.random.set_state(state)
    return {"moran_i": float(result.I), "p_perm": float(result.p_sim)}
```

- [ ] **Step 4: Implement required plotting interfaces**

```python
# src/monroe_ml/visualization.py
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import statsmodels.api as sm


def plot_metric_comparison(frame, metric):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=frame, x="model", y=metric, ax=ax, color="#4472C4")
    ax.set_title(f"Grouped-CV {metric.upper()} by model")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig


def plot_tract_map(geodata, column, title, cmap="viridis", vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(8, 8))
    geodata.plot(column=column, cmap=cmap, linewidth=0.05, edgecolor="white",
                 legend=True, ax=ax, vmin=vmin, vmax=vmax)
    ax.set_axis_off()
    ax.set_title(title)
    fig.tight_layout()
    return fig
```

```python
def plot_correlation_heatmap(correlation_frame):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(correlation_frame, center=0, cmap="vlag", square=True, ax=ax)
    ax.set_title("ACS predictor correlations")
    fig.tight_layout()
    return fig


def plot_ols_diagnostics(observed, predicted, residual, leverage, cooks_distance):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].scatter(predicted, residual, s=10, alpha=0.5)
    axes[0, 0].axhline(0, color="black", linewidth=1)
    axes[0, 0].set(xlabel="Fitted", ylabel="Residual", title="Residuals vs fitted")
    sm.qqplot(np.asarray(residual), line="45", ax=axes[0, 1])
    axes[0, 1].set_title("Normal Q-Q")
    axes[1, 0].scatter(leverage, cooks_distance, s=10, alpha=0.5)
    axes[1, 0].set(xlabel="Leverage", ylabel="Cook's distance", title="Influence")
    axes[1, 1].scatter(observed, predicted, s=10, alpha=0.5)
    limits = [min(np.min(observed), np.min(predicted)), max(np.max(observed), np.max(predicted))]
    axes[1, 1].plot(limits, limits, color="black", linewidth=1)
    axes[1, 1].set(xlabel="Observed", ylabel="Predicted", title="Observed vs predicted")
    fig.tight_layout()
    return fig


def plot_coefficient_stability(coefficient_frame):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.pointplot(data=coefficient_frame, y="feature", x="coefficient", hue="model",
                  errorbar="sd", dodge=True, ax=ax)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title("Standardized coefficient stability across outer folds")
    fig.tight_layout()
    return fig


def plot_pca_summary(explained_variance, loadings):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cumulative = np.cumsum(np.asarray(explained_variance))
    axes[0].plot(np.arange(1, len(cumulative) + 1), cumulative, marker="o")
    axes[0].axhline(0.90, color="black", linestyle="--")
    axes[0].set(xlabel="Number of components", ylabel="Cumulative explained variance",
                title="PCA explained variance")
    sns.heatmap(loadings.iloc[:, :3], center=0, cmap="vlag", ax=axes[1])
    axes[1].set_title("Loadings for first three components")
    fig.tight_layout()
    return fig


def plot_observed_predicted_residual_maps(geodata, observed_col, predicted_col):
    mapped = geodata.copy()
    mapped["_residual"] = mapped[observed_col] - mapped[predicted_col]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    for ax, column, title, cmap in [
        (axes[0], observed_col, "Observed Gi*", "viridis"),
        (axes[1], predicted_col, "OOF predicted Gi*", "viridis"),
        (axes[2], "_residual", "OOF residual", "coolwarm"),
    ]:
        mapped.plot(column=column, cmap=cmap, linewidth=0, legend=True, ax=ax)
        ax.set_axis_off()
        ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_roc_pr_curves(curve_frame):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.lineplot(data=curve_frame.query("curve == 'roc'"), x="x", y="y",
                 hue="model", ax=axes[0])
    sns.lineplot(data=curve_frame.query("curve == 'pr'"), x="x", y="y",
                 hue="model", ax=axes[1])
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    fig.tight_layout()
    return fig


def plot_calibration(calibration_frame):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.lineplot(data=calibration_frame, x="mean_probability", y="observed_fraction",
                 hue="model", marker="o", ax=ax)
    ax.plot([0, 1], [0, 1], color="black", linestyle="--")
    ax.set(xlim=(0, 1), ylim=(0, 1), title="OOF probability calibration")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(confusion):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set(xlabel="Predicted", ylabel="Observed", title="OOF confusion matrix")
    fig.tight_layout()
    return fig


def plot_hotspot_error_map(geodata, observed_col, probability_col, threshold):
    mapped = geodata.copy()
    predicted = mapped[probability_col].ge(threshold)
    observed = mapped[observed_col].astype(bool)
    mapped["_error"] = np.select(
        [observed & predicted, ~observed & predicted, observed & ~predicted],
        ["true_positive", "false_positive", "false_negative"], default="true_negative",
    )
    fig, ax = plt.subplots(figsize=(8, 8))
    mapped.plot(column="_error", categorical=True, legend=True, linewidth=0, ax=ax)
    ax.set_axis_off()
    ax.set_title("OOF hotspot classification errors")
    fig.tight_layout()
    return fig
```

Add one smoke-test call per function to `tests/test_visualization.py`.

- [ ] **Step 5: Save all figures through one controlled writer**

```python
from pathlib import Path


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
```

- [ ] **Step 6: Run smoke tests and commit**

Run: `pytest tests/test_diagnostics.py tests/test_visualization.py -v && pytest -q`  
Expected: numerical summaries and all plot smoke tests PASS with the noninteractive test backend.

```bash
git add src/monroe_ml/diagnostics.py src/monroe_ml/visualization.py tests/test_diagnostics.py tests/test_visualization.py
git commit -m "feat: add model diagnostics and spatial visualizations"
```

---

### Task 9: Implement Sensitivity Analyses and Exploratory Clustering

**Files:**
- Create: `src/monroe_ml/clustering.py`
- Create: `scripts/run_sensitivity.py`
- Test: `tests/test_clustering.py`
- Modify: `config/project.yaml`

**Interfaces:**
- Consumes: primary target table, population, Queen/KNN weights, ACS features, primary metrics JSON
- Produces: sensitivity metrics/overlaps and K-Means/GMM selection/profile tables

- [ ] **Step 1: Write clustering selection tests**

```python
# tests/test_clustering.py
import numpy as np
from sklearn.datasets import make_blobs

from monroe_ml.clustering import fit_kmeans_grid, fit_gmm_grid


def test_cluster_grids_evaluate_k_two_through_six() -> None:
    X, _ = make_blobs(n_samples=120, centers=3, random_state=42)
    assert fit_kmeans_grid(X, range(2, 7), seed=42)["k"].tolist() == [2, 3, 4, 5, 6]
    assert fit_gmm_grid(X, range(2, 7), seed=42)["k"].tolist() == [2, 3, 4, 5, 6]
```

- [ ] **Step 2: Implement exact clustering grids**

```python
# src/monroe_ml/clustering.py
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture


def fit_kmeans_grid(X, k_values=range(2, 7), seed=42):
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": model.inertia_,
                     "silhouette": silhouette_score(X, model.labels_)})
    return pd.DataFrame(rows)


def fit_gmm_grid(X, k_values=range(2, 7), seed=42):
    rows = []
    for k in k_values:
        model = GaussianMixture(n_components=k, covariance_type="full",
                                n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "aic": model.aic(X), "bic": model.bic(X)})
    return pd.DataFrame(rows)
```

- [ ] **Step 3: Implement deterministic sensitivity selection**

`scripts/run_sensitivity.py` must read primary grouped-CV metrics, select the lowest pooled-RMSE model among `ridge`, `lasso`, and `elastic_net`, and rerun `ols`, the selected regularized model, and `pcr` on:

1. Queen count-based Gi*;
2. Queen rate-based Gi* on the 2,243 populated-tract geometry with newly constructed Queen weights and `log_total_population` removed;
3. KNN-8 count-based Gi*.

It must also calculate Queen/KNN z-score Pearson correlation, hotspot Jaccard overlap, and FDR-adjusted hotspot counts using `statsmodels.stats.multitest.multipletests(p_values, alpha=0.05, method="fdr_bh")[0]`.

- [ ] **Step 4: Produce cluster profiles without outcome leakage**

Standardize the 12 non-population ACS numeric features. Choose K-Means `k` by maximum silhouette and GMM `k` by minimum BIC. Save assignments, GMM maximum posterior probability, standardized cluster means, and observed hotspot prevalence by cluster. Do not feed Gi*, hotspot labels, borough, or coordinates into clustering.

- [ ] **Step 5: Run tests and commit**

Run: `pytest tests/test_clustering.py -v && pytest -q`  
Expected: grid, determinism, selection, and profile tests PASS.

```bash
git add src/monroe_ml/clustering.py scripts/run_sensitivity.py tests/test_clustering.py config/project.yaml
git commit -m "feat: add spatial sensitivity and tract clustering analyses"
```

---

### Task 10: Orchestrate Experiments and Persist Reproducible Artifacts

**Files:**
- Create: `src/monroe_ml/experiment.py`
- Create: `scripts/build_dataset.py`
- Create: `scripts/run_regression.py`
- Create: `scripts/run_classification.py`
- Create: `scripts/make_report_assets.py`
- Test: `tests/test_integration.py`

**Interfaces:**
- Consumes: `ProjectConfig` and modules from Tasks 2–9
- Produces: processed GeoParquet, CSV/JSON metrics, OOF predictions, figures, tables, config snapshot, and manifest

- [ ] **Step 1: Write an integration test using tiny fixture files**

```python
# tests/test_integration.py
from pathlib import Path

from monroe_ml.experiment import ArtifactManifest


def test_manifest_rejects_missing_required_artifact(tmp_path: Path) -> None:
    manifest = ArtifactManifest(tmp_path)
    manifest.record("metrics", tmp_path / "metrics.csv")
    try:
        manifest.validate(["metrics"])
    except FileNotFoundError as exc:
        assert "metrics.csv" in str(exc)
    else:
        raise AssertionError("Missing artifact was not rejected")
```

- [ ] **Step 2: Implement atomic artifact writing and manifest validation**

```python
# src/monroe_ml/experiment.py
from dataclasses import dataclass, field
from pathlib import Path
import json


@dataclass
class ArtifactManifest:
    root: Path
    entries: dict[str, str] = field(default_factory=dict)

    def record(self, name: str, path: Path) -> None:
        self.entries[name] = str(path)

    def validate(self, required: list[str]) -> None:
        for name in required:
            path = Path(self.entries[name])
            if not path.exists():
                raise FileNotFoundError(path)

    def write(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "manifest.json").write_text(
            json.dumps(self.entries, indent=2, sort_keys=True), encoding="utf-8"
        )
```

- [ ] **Step 3: Build thin command-line scripts**

Each script must expose `main(config_path: Path) -> None`, parse only `--config`, and call package functions. Required commands:

```bash
python scripts/build_dataset.py --config config/project.yaml
python scripts/run_regression.py --config config/project.yaml
python scripts/run_classification.py --config config/project.yaml
python scripts/run_sensitivity.py --config config/project.yaml
python scripts/make_report_assets.py --config config/project.yaml
```

`build_dataset.py` writes `artifacts/data/tract_modeling_data.parquet` and `artifacts/data/data_audit.json`. Regression and classification scripts write fold metrics, pooled metrics, parameters, OOF predictions, coefficient/selection summaries, and residual diagnostics. Every run copies the complete YAML configuration to `artifacts/run_config.yaml`.

- [ ] **Step 4: Require a complete final artifact set**

```python
REQUIRED_ARTIFACTS = [
    "data_audit", "tract_data", "regression_fold_metrics", "regression_oof",
    "classification_metrics", "classification_oof", "sensitivity_metrics",
    "table_model_comparison", "figure_gistar_map", "figure_regression_maps",
    "figure_pr_calibration", "run_config",
]
```

- [ ] **Step 5: Run the fixture integration test and commit**

Run: `pytest tests/test_integration.py -v && pytest -q`  
Expected: atomic write, manifest, and toy end-to-end tests PASS.

```bash
git add src/monroe_ml/experiment.py scripts tests/test_integration.py
git commit -m "feat: orchestrate reproducible final project experiments"
```

---

### Task 11: Write the English LaTeX Report and Reproduction Guide

**Files:**
- Modify: `README.md`
- Create: `report/main.tex`
- Create: `report/references.bib`
- Create: `report/sections/01_abstract.tex`
- Create: `report/sections/02_introduction.tex`
- Create: `report/sections/03_background.tex`
- Create: `report/sections/04_data.tex`
- Create: `report/sections/05_methodology.tex`
- Create: `report/sections/06_results.tex`
- Create: `report/sections/07_discussion.tex`
- Create: `report/sections/08_conclusion.tex`
- Create: `scripts/check_report_assets.py`

**Interfaces:**
- Consumes: finalized artifacts and citations
- Produces: reproducible English PDF and GitHub-ready instructions

- [ ] **Step 1: Create the report shell with the required section order**

```tex
% report/main.tex
\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,subcaption,hyperref,natbib}
\graphicspath{{../artifacts/figures/}}
\title{Explaining and Predicting Spatial Concentrations of Arrests in New York City}
\author{Yun Yueh (Sunny)}
\date{November 2026}
\begin{document}
\maketitle
\input{sections/01_abstract}
\input{sections/02_introduction}
\input{sections/03_background}
\input{sections/04_data}
\input{sections/05_methodology}
\input{sections/06_results}
\input{sections/07_discussion}
\input{sections/08_conclusion}
\bibliographystyle{apalike}
\bibliography{references}
\end{document}
```

- [ ] **Step 2: Write sections directly from the approved design and frozen artifacts**

Use the section requirements in the design spec. Every numeric result in Results, Discussion, Abstract, and Conclusion must be copied from an artifact table or JSON value. Every model subsection must contain its objective, assumptions, optimization, tuned hyperparameters, evaluation, and interpretation. Use “associated with” and “predicts,” never “causes.”

- [ ] **Step 3: Build the bibliography from primary sources**

Include the NYC Open Data dataset pages, U.S. Census ACS 2024 five-year release and table sources, Getis and Ord's local spatial-statistics source, PySAL documentation or software citation, scikit-learn software citation, and the course notes. Verify author, year, title, venue, and URL/DOI before adding each BibTeX entry.

- [ ] **Step 4: Add an automated report-asset checker**

```python
# scripts/check_report_assets.py
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
tex = "\n".join(path.read_text(encoding="utf-8") for path in (root / "report").rglob("*.tex"))
missing = []
for relative in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex):
    candidate = root / "artifacts" / "figures" / relative
    if not candidate.exists() and not candidate.with_suffix(".pdf").exists() and not candidate.with_suffix(".png").exists():
        missing.append(str(candidate))
if missing:
    raise SystemExit("Missing report figures:\n" + "\n".join(missing))
print("All report figures exist")
```

- [ ] **Step 5: Complete README reproduction instructions**

Document exact raw-file placement, environment installation, the five script commands in order, expected runtime class, expected artifact directories, test command, LaTeX build command, and ethical-use statement. State that the raw NYPD CSV is intentionally excluded from Git.

- [ ] **Step 6: Compile, inspect, and commit the report source**

Run:

```bash
python scripts/check_report_assets.py
cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Expected: asset checker prints `All report figures exist`; `report/main.pdf` builds without missing references, missing citations, overfull content that obscures text, or unresolved labels.

```bash
git add README.md report scripts/check_report_assets.py
git commit -m "docs: add final report and reproduction guide"
```

---

### Task 12: Run the Full Reproduction and Submission Audit

**Files:**
- Create: `scripts/audit_submission.py`
- Modify: files only when the audit identifies a concrete defect

**Interfaces:**
- Consumes: complete repository and local raw inputs
- Produces: passing tests, clean rerun, final PDF, and auditable deliverable checklist

- [ ] **Step 1: Implement the submission audit**

```python
# scripts/audit_submission.py
from pathlib import Path

root = Path(__file__).resolve().parents[1]
required = [
    root / "README.md", root / "report/main.pdf",
    root / "artifacts/manifest.json", root / "artifacts/data/data_audit.json",
    root / "artifacts/tables/model_comparison.csv",
    root / "artifacts/tables/classification_metrics.csv",
]
missing = [str(path) for path in required if not path.exists()]
if missing:
    raise SystemExit("Missing submission files:\n" + "\n".join(missing))
if (root / "NYPD_Arrests_Data_(Historic)_20261116.csv").stat().st_size < 1_000_000:
    raise SystemExit("Historic arrest source file is unexpectedly small")
print("Submission audit passed")
```

- [ ] **Step 2: Run static checks and all tests**

Run: `ruff check src scripts tests && pytest --cov=monroe_ml --cov-report=term-missing -q`  
Expected: Ruff PASS; all tests PASS; core data, spatial, feature, model, and evaluation modules have exercised paths.

- [ ] **Step 3: Rebuild every artifact in order**

Run:

```bash
python scripts/build_dataset.py --config config/project.yaml
python scripts/run_regression.py --config config/project.yaml
python scripts/run_classification.py --config config/project.yaml
python scripts/run_sensitivity.py --config config/project.yaml
python scripts/make_report_assets.py --config config/project.yaml
```

Expected: no raw file is modified; manifest validation passes; OOF predictions cover all 2,243 modeling tracts once per model; required metrics, figures, and tables are regenerated.

- [ ] **Step 4: Rebuild and inspect the final PDF**

Run:

```bash
python scripts/check_report_assets.py
cd report && latexmk -C && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
cd .. && python scripts/audit_submission.py
```

Expected: the PDF compiles from a clean LaTeX build and submission audit prints `Submission audit passed`.

- [ ] **Step 5: Check Git scope before the final commit**

Run: `git status --short && git ls-files | rg 'NYPD|Final Project_Sunny|tmp/|\.codex-work'`  
Expected: no large raw CSV, prior PDF, temp render, or `.codex-work` file is tracked.

- [ ] **Step 6: Commit verified final deliverables**

```bash
git add src scripts tests config README.md pyproject.toml report docs
git commit -m "feat: complete reproducible NYC arrest hotspot final project"
```

---

## Execution Order and Cut Line

Tasks 1–8 and 10–12 are required for the graded project. Task 9's sensitivity work is required, while its K-Means/GMM subsection is the first cut if required supervised results, spatial evaluation, or the report are not stable by November 26. No optional analysis may delay grouped-CV results, mapped residual interpretation, the English report, or the clean reproduction audit.
