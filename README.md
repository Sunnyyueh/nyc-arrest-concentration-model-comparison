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

The raw CSV files are not committed because the NYPD arrest file is large. Download or prepare:

- NYPD Arrests Data (Historic), filtered by the pipeline to calendar year 2025;
- NYC 2020 Census Tracts;
- 2020-2024 ACS five-year tract estimates prepared with the variables listed in the report.

Place the files at the paths configured in `config/project.yaml`. The public data sources and the
exact feature definitions are cited in the final report.

## Reproduce the analysis

Create a Python 3.12 environment and install the package:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

Place the three source CSV files at the paths configured in
`config/project.yaml`, then run the complete analysis:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_analysis.py --config config/project.yaml
```

Generated tables, figures, model parameters, predictions, and the modeling dataset are written to
`artifacts/`. Report-ready figures and summary tables are committed so the included reports can be
rebuilt after cloning. Larger intermediate files remain ignored and can be regenerated from the
source data and code.

Build the final editable report after the analysis finishes:

```bash
PYTHONPATH=src:. .venv/bin/python scripts/build_student_report.py
```

The Word file is written to
`output/docx/NYC_Arrest_Hotspot_Final_Project_Student_Style.docx`.

To regenerate the submission PDF with LibreOffice:

```bash
mkdir -p output/pdf
libreoffice --headless --convert-to pdf \
  --outdir output/pdf \
  output/docx/NYC_Arrest_Hotspot_Final_Project_Student_Style.docx
```

The verified final Word and PDF files are included in `output/` for convenient review.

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
frequency, spatial residual mapping, and a reproducible editable report.
Residual spatial tests, land-use features, classifier calibration, and
target-sensitivity analyses remain possible extensions.

## Repository structure

- `src/monroe_ml/`: data loading, feature construction, spatial statistics, models, and figures;
- `scripts/run_analysis.py`: complete analysis entry point;
- `scripts/build_student_report.py`: final Word report builder;
- `report/final_report_student_style.md`: report text source;
- `config/project.yaml`: input paths, analysis year, and random seed;
- `tests/`: unit and report-generation tests;
- `output/`: verified final report files.

## Main finding

Forward-BIC OLS and Elastic Net were practically tied, with pooled out-of-fold RMSE values of
0.43264 and 0.43281. Both improved on the mean baseline, but the best out-of-fold R-squared was
only 0.169. The ACS variables therefore provide a modest predictive signal but do not explain most
of the spatial variation in the 2025 arrest-concentration outcome.
