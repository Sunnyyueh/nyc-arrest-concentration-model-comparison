# NYC Arrest Concentration Model Comparison

This project compares several regression models for census-tract arrest
concentration in New York City. One row in the modeling data is one census
tract. The outcome is the 2025 Local Getis-Ord Gi* z-score calculated from
arrest counts. The predictors are 13 tract-level variables from the 2020–2024
ACS 5-year estimates.

## Files

- `prepare_data.py` assigns 2025 arrests to census tracts, joins the ACS data,
  calculates Local Gi*, and creates the modeling data.
- `compare_models.py` compares the models with NTA-grouped cross-validation and
  saves the result tables.
- `make_figures.py` creates the maps and model comparison figures.
- `data/` contains the three input files needed to run the analysis.
- `artifacts/` contains the result tables and figures.

## Run the project

This project was run with Python 3.12.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Run the three files in this order:

```bash
.venv/bin/python prepare_data.py
.venv/bin/python compare_models.py
.venv/bin/python make_figures.py
```

The first file can also be run with fewer Gi* permutations for a quick check:

```bash
.venv/bin/python prepare_data.py --permutations 9
```

## Models compared

The main comparison includes a mean baseline, Full OLS, Forward-BIC OLS,
Ridge, Lasso, Elastic Net, and principal components regression (PCR). I used
five outer folds grouped by NTA, so census tracts from the same NTA stay in the
same fold. Ridge, Lasso, Elastic Net, and PCR use three inner grouped folds to
choose their tuning values. A logistic regression is included as a secondary
analysis of the hotspot label.

## Main result

Forward-BIC OLS and Elastic Net had almost the same out-of-fold RMSE: 0.43264
and 0.43281. Both were better than the mean baseline, but the best out-of-fold
R-squared was 0.169. The ACS variables help predict broad differences between
tracts, but most of the tract-level variation is still not explained by these
variables.

The input arrest file contains only the date and coordinates needed for this
analysis. It is a 2025 subset of the larger NYPD historical file.
