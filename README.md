# NYC Arrest Concentration Model Comparison

This project uses 2020–2024 ACS census-tract characteristics to explain and
predict 2025 New York City arrest concentrations. The primary outcome is a
local Getis–Ord Gi* z-score computed from tract arrest counts. Arrests are
treated as records of police activity, not as a direct measure of all crime.

## Core models

- Mean-only prediction baseline
- Full ordinary least squares and Forward-BIC OLS
- Ridge, Lasso, and Elastic Net
- Principal-components regression
- Logistic regression for hotspot classification

## Data

The repository includes the three prepared public input files required by the analysis:

- `data/nypd_arrests_2025.csv`: 278,953 valid 2025 arrest records containing only arrest date,
  latitude, and longitude;
- `data/2020_census_tracts.csv`: 2,325 NYC census tracts with borough, NTA, and geometry;
- `data/acs_2020_2024_nyc_tract_features.csv`: 2,325 tract-level ACS records with the 13
  model features.

The original 1.4 GB NYPD historical file is not committed. The included 2025 subset removes all
unused arrest fields and is sufficient to reproduce the analysis.

## Reproduce the analysis

Create a Python 3.12 environment and install the package:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

Run the analysis in three steps. The first step assigns arrests to census tracts,
joins the ACS variables, and calculates the Local Gi* outcome:

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_data.py --config config/project.yaml
```

The second step fits the regression and classification models and saves their
out-of-fold predictions, metrics, coefficients, and selected settings:

```bash
PYTHONPATH=src .venv/bin/python scripts/fit_models.py --config config/project.yaml
```

The third step creates the maps and model-comparison figures from the saved results:

```bash
PYTHONPATH=src .venv/bin/python scripts/make_figures.py --config config/project.yaml
```

All intermediate data, tables, figures, model parameters, and predictions are
written to `artifacts/`. Result figures and summary tables are committed for
review. Larger intermediate modeling files remain ignored because the three
commands regenerate them.

## Validation

```bash
PYTHONPATH=src:. .venv/bin/python -m pytest -q
.venv/bin/ruff check src tests scripts
```

## Current scope

This version includes seven regression specifications, nested NTA-grouped
cross-validation for tuned regression models, Forward-BIC selection, VIF and
condition-number diagnostics, coefficient paths, a secondary regularized
logistic classifier, fold-level error comparisons, Forward-BIC selection
frequency, and spatial residual mapping.
Residual spatial tests, land-use features, classifier calibration, and
target-sensitivity analyses remain possible extensions.

## Repository structure

- `src/nyc_arrest_project/`: shared data, feature, spatial, model, and figure functions;
- `scripts/prepare_data.py`: arrest aggregation, ACS merge, Local Gi*, and modeling cohort;
- `scripts/fit_models.py`: grouped cross-validation, model comparison, and numeric results;
- `scripts/make_figures.py`: maps and model-comparison figures built from saved results;
- `data/`: prepared arrest, tract, and ACS inputs required by the analysis;
- `config/project.yaml`: input paths, analysis year, and random seed;
- `tests/`: unit tests for configuration, data, models, spatial statistics, and figures;
- `artifacts/tables/` and `artifacts/figures/`: generated model results.

## Main finding

Forward-BIC OLS and Elastic Net were practically tied, with pooled out-of-fold RMSE values of
0.43264 and 0.43281. Both improved on the mean baseline, but the best out-of-fold R-squared was
only 0.169. The ACS variables therefore provide a modest predictive signal but do not explain most
of the spatial variation in the 2025 arrest-concentration outcome.
