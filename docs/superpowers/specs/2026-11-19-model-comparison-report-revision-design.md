# Model Comparison and Report Revision Design

## Purpose

Revise the NYC arrest-hotspot final project so that the report demonstrates how the course models are applied, tuned, compared, and interpreted. The finished report should read like a careful student project: concrete about the data and results, modest about what the models can establish, and free of generic or inflated phrasing.

## Scope

The primary task remains tract-level prediction of the local Getis-Ord statistic for 2025 NYPD arrests using 2020-2024 ACS 5-year tract estimates. The secondary hotspot classification remains in the report, but the new work concentrates on regression model comparison and coefficient interpretation.

The regression comparison will include:

1. Mean-only baseline using `DummyRegressor`.
2. Full OLS using all 13 predictors.
3. Forward-BIC OLS using greedy forward selection.
4. Ridge regression.
5. Lasso regression.
6. Elastic Net regression.
7. Principal Component Regression (PCR).

K-means and Gaussian mixture models will not appear in the predictive comparison because they optimize clustering objectives rather than out-of-sample regression error. Adding them would increase the number of models without answering the same question.

## Evaluation Design

All regression models will use five-fold `GroupKFold`, with Neighborhood Tabulation Area (NTA) as the grouping variable. Every tract receives one out-of-fold prediction.

Tuned models use nested grouped cross-validation. For each outer training fold, a three-fold grouped inner loop selects hyperparameters. The selected pipeline then predicts the untouched outer fold. Preprocessing, PCA, and forward selection remain inside the fitted pipeline so the outer test fold cannot influence them.

The report will give pooled out-of-fold RMSE, MAE, and R-squared, plus the standard deviation of fold-level RMSE. Model complexity will be reported as the number of active predictors, the number of principal components, or the baseline mean. The final full-data fit is used only for coefficient interpretation and selected-feature reporting; it is not substituted for out-of-fold performance.

## Forward-BIC OLS

Forward selection starts with an intercept-only model. At each step, it tests each remaining standardized predictor and adds the predictor that gives the lowest Bayesian Information Criterion. Selection stops when no candidate lowers BIC. The selector is fitted separately within every outer training fold and once on all observations for the descriptive coefficient table.

This model provides a course-aligned alternative to Lasso variable selection. It also creates a useful comparison: BIC makes discrete include-or-exclude decisions, while regularization shrinks all coefficients and may set some of them to zero.

## Diagnostics and Coefficient Adjustment

Collinearity diagnostics will be calculated on median-imputed, standardized predictors. The output will include the variance inflation factor for each predictor and the condition number of the standardized predictor cross-product matrix. These are descriptive checks on predictor redundancy, not hypothesis tests or proof that OLS assumptions are satisfied.

A two-panel coefficient path figure will show Ridge and Lasso coefficients over a logarithmic alpha grid. A compact coefficient table will compare Full OLS, Forward-BIC OLS, Ridge, Lasso, and Elastic Net for a small set of substantively useful ACS predictors. Coefficients are on the standardized scale so their magnitudes are comparable within each model.

## Report Structure and Voice

The revised report will retain the existing abstract-to-conclusion structure while adding:

- a short baseline and selection subsection;
- a clear nested grouped cross-validation explanation;
- a model comparison table with fold variability and complexity;
- a collinearity diagnostic table;
- the coefficient path figure and focused coefficient comparison;
- a discussion of why regularized models differ from OLS and why small metric differences should not be overstated.

Writing will use first person where it explains an actual modeling decision (for example, “I grouped folds by NTA”). Results will be described with exact values and direct comparisons. The text will avoid unsupported causal language, ceremonial transitions, generic claims about “valuable insights,” and repetitive three-part summaries.

## Deliverables

- Updated, tested analysis code and saved CSV/JSON/PNG artifacts.
- Revised Markdown report source.
- A new editable Word document with native equations, accessible figures, page numbers, and consistent black headings.
- A rendered page-by-page visual check and automated DOCX structure/accessibility audits.

## Acceptance Criteria

- Regression predictions are produced by leakage-safe nested grouped cross-validation.
- The metrics table contains all seven regression models and finite RMSE, fold RMSE SD, MAE, and R-squared values.
- Forward-BIC coefficients map correctly back to the original feature list.
- VIF, condition number, and coefficient paths are reproducible from the modeling data.
- The prose distinguishes predictive association from causation and full-data interpretation from out-of-fold evaluation.
- The final DOCX opens as an editable Word file, renders without clipping or overlap, and contains the expected tables, figures, page numbers, equations, and image alternative text.
