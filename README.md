# NYC Arrest Hotspot Statistical Learning Project

This project uses 2020–2024 ACS census-tract characteristics to explain and
predict 2025 New York City arrest concentrations. The primary outcome is a
local Getis–Ord Gi* z-score computed from tract arrest counts. Arrests are
treated as records of police activity, not as a direct measure of all crime.

## Core models

- Ordinary least squares
- Ridge, Lasso, and Elastic Net
- Principal-components regression
- Logistic regression for hotspot classification

## Run

```bash
.venv/bin/python scripts/run_analysis.py --config config/project.yaml
```

Generated tables, figures, and the modeling dataset are written to `artifacts/`.
