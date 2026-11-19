# NYC Arrest Hotspot Statistical Learning Project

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

## Run

Create a Python 3.12 environment and install the package:

```bash
python3.12 -m venv .venv
.venv/bin/pip install ".[dev]"
```

Place the three source CSV files at the paths configured in
`config/project.yaml`, then run the complete analysis:

```bash
.venv/bin/python scripts/run_analysis.py --config config/project.yaml
```

Generated tables, figures, and the modeling dataset are written to `artifacts/`.
Build the English report after the analysis finishes:

```bash
.venv/bin/python scripts/build_report.py
```

The PDF is written to
`output/pdf/NYC_Arrest_Hotspot_Final_Project_Draft.pdf`.

Build the editable Word version from the same report source:

```bash
.venv/bin/python scripts/build_docx.py
```

The Word document is written to
`output/docx/NYC_Arrest_Hotspot_Final_Project_Visual_Results.docx`.

## Validation

```bash
.venv/bin/pytest -q
.venv/bin/ruff check src tests scripts
```

## Current scope

This version includes seven regression specifications, nested NTA-grouped
cross-validation for tuned regression models, Forward-BIC selection, VIF and
condition-number diagnostics, coefficient paths, a secondary regularized
logistic classifier, fold-level error comparisons, Forward-BIC selection
frequency, spatial residual mapping, and a reproducible editable report.
Residual spatial tests, land-use features, classifier calibration, and
target-sensitivity analyses remain possible extensions.
