# Result Visuals and Map Enhancement Design

## Purpose

Add a small set of result visuals to the revised NYC arrest-hotspot report so the model comparison is easier to evaluate. The new material should reveal variation, stability, and spatial error rather than repeat values already present in the main regression table.

## Scope

The fitted models, targets, predictors, validation design, and reported conclusions do not change. The enhancement uses the existing nested grouped cross-validation outputs and adds three result views plus one compact table:

1. Outer-fold RMSE distribution plot.
2. Fold-by-fold RMSE table.
3. Forward-BIC selection-frequency plot.
4. Best-model out-of-fold residual map.

The current overall RMSE chart, observed-versus-predicted scatter plot, coefficient path plot, coefficient heatmap, arrest-count map, and Gi* map remain in the report.

## New Visuals

### Outer-fold RMSE distribution

Show the five outer-fold RMSE values for every regression model on a shared horizontal scale. Use one row per model, small circular marks for folds, and a contrasting diamond for pooled out-of-fold RMSE. Order models by pooled RMSE. This plot answers whether a small average difference is consistent across folds or smaller than the variation caused by changing held-out NTAs.

### Fold-by-fold RMSE table

Create a seven-row table with columns for Fold 1 through Fold 5. Keep values to three decimals. The main regression table continues to report pooled RMSE, fold SD, MAE, R-squared, and complexity; the new table provides the actual fold evidence behind the SD column.

### Forward-BIC selection frequency

Count how often each predictor appears in the five outer-fold Forward-BIC models. Plot only predictors selected at least once, sorted by frequency. Label every bar with the count out of five. This view distinguishes the consistently selected no-vehicle predictor from socioeconomic variables that alternate across training samples.

### Spatial residual map

Map out-of-fold residuals for the best regression model, defined as observed Gi* minus predicted Gi*. Use a diverging scale centered at zero and symmetric limits based on the 98th percentile of absolute residuals. Red indicates underprediction and blue indicates overprediction. The map is descriptive and must not be framed as proof of residual spatial autocorrelation.

## Report Placement

- Keep the main model table and overall RMSE bar chart in Section 5.1.
- Place the fold RMSE plot and fold-by-fold table immediately after the main comparison.
- Place the residual map after the observed-versus-predicted scatter plot.
- Place the Forward-BIC frequency plot at the beginning of Section 5.3, before the coefficient table.
- Renumber downstream tables and figures consistently.

The new results discussion will state whether rankings change across folds and identify the spatial pattern of large positive and negative residuals without naming causal explanations.

## Data and Artifacts

The analysis script will create:

- `artifacts/tables/regression_fold_rmse_table.csv`
- `artifacts/tables/forward_bic_selection_frequency.csv`
- `artifacts/figures/regression_fold_rmse.png`
- `artifacts/figures/forward_bic_selection_frequency.png`
- `artifacts/figures/best_model_residual_map.png`

The residual map is built from the same GeoDataFrame used for the current scatter plot and maps. No additional external data are required.

## Document Design

The new plots will use the existing navy, blue, orange, and red palette, Arial-compatible labels, white backgrounds, and captions matching the current report. Tables retain the dark-blue header, white text, alternating pale-blue rows, and light-gray borders. The additions should increase the document by no more than four pages and should not reduce body text or figure labels below their current readable sizes.

## Verification

- Unit tests confirm that each new visualization function creates a non-empty PNG from synthetic inputs.
- Artifact checks confirm seven models by five fold values, valid selection counts from one to five, and one residual per modeling tract.
- The DOCX is rendered with the canonical renderer and every page is visually inspected.
- DOCX structure and accessibility audits are rerun after the new tables and figures are inserted.

## Acceptance Criteria

- The report presents model performance at both pooled and fold levels.
- Forward-BIC selection stability is visible without reading JSON parameters.
- The residual map clearly defines positive and negative residual directions.
- Figure and table numbering is sequential and captions match the displayed content.
- The final editable Word document has no clipped tables, unreadable legends, overlapping elements, or unexplained large blank pages.
