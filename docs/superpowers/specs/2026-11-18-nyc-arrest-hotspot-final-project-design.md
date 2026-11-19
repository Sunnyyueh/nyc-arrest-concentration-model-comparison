# NYC Arrest Hotspot Final Project Design

**Status:** Approved for planning on 2026-11-18  
**Report language:** English  
**Implementation language:** Python  
**Submission deadline:** 2026-11-29 at 11:59 PM

## 1. Project Identity

### Recommended title

**Explaining and Predicting Spatial Concentrations of Arrests in New York City: Statistical Learning with 2020–2024 ACS Census-Tract Characteristics**

Recommended subtitle:

**A Comparison of Linear, Regularized, Dimension-Reduction, and Classification Models**

The report must consistently use **arrests**, not **crimes**. The outcome records police arrests at event locations and cannot be interpreted as the incidence of all crimes or as the behavior of tract residents.

### Objective

Combine 2020–2024 American Community Survey (ACS) tract characteristics with geocoded 2025 NYPD arrests to study whether socioeconomic and housing characteristics explain and predict spatial concentrations of arrests. The project compares models taught in CS655 and emphasizes mathematical formulation, assumptions, optimization, interpretation, and failure modes rather than selecting a winner only by predictive accuracy.

### Research questions

1. **Socioeconomic association:** To what extent are 2020–2024 census-tract socioeconomic and housing characteristics associated with the spatial concentration of arrests in New York City in 2025?
2. **Model comparison:** How do ordinary least squares, subset selection, regularized regression, and principal-components regression differ in predictive accuracy, coefficient stability, feature selection, and interpretability?
3. **Hotspot classification:** Can logistic regression identify census tracts that are statistically significant arrest hotspots, and which tract characteristics are most strongly associated with hotspot probability?
4. **Robustness:** Do the conclusions remain consistent when arrest concentration is calculated from population-adjusted arrest rates rather than raw arrest counts?

### Hypotheses

- Higher poverty, unemployment, housing vacancy, and income inequality will tend to be associated with higher count-based Gi* z-scores.
- Higher household income and educational attainment will tend to be associated with lower count-based Gi* z-scores.
- Correlation among ACS predictors will make unregularized OLS coefficients less stable than Ridge, Lasso, or Elastic Net estimates.
- Lasso will produce a sparse model, Ridge will retain correlated features with shrunken coefficients, and Elastic Net will provide a compromise when correlated variables carry related signal.
- PCA will reduce predictor collinearity but will not necessarily improve prediction because it preserves predictor variance without using the outcome.
- Population-adjusted targets will change the apparent importance of low-population, commercial, transportation, and tourist tracts.

These are testable expectations, not predetermined conclusions. All language in the report must remain associational and predictive rather than causal.

## 2. Scope

### Required analyses

1. Construct 2025 tract-level arrest counts and count-based Getis–Ord Gi* statistics.
2. Fit a mean-only baseline, full OLS, forward-BIC OLS, Ridge, Lasso, Elastic Net, and principal-components regression (PCR) to the continuous Gi* target.
3. Fit logistic regression to the binary hotspot target and compare it with a prevalence-only baseline.
4. Evaluate models with nested, NTA-grouped cross-validation and generate out-of-fold predictions.
5. Compare random K-fold results with grouped results to demonstrate the effect of spatial leakage.
6. Perform count-versus-population-rate and Queen-versus-KNN sensitivity analyses.
7. Interpret coefficients, coefficient stability, selected features, PCA loadings, classification probabilities, residual spatial autocorrelation, and mapped error patterns.

### Supporting analyses

- K-Means and Gaussian mixture models (GMMs) will summarize tract socioeconomic profiles. They are exploratory supporting analyses, not competitors in the supervised model leaderboard.
- ACS margins of error will be used for a data-quality audit and optional high-uncertainty sensitivity table. They will not be substantive model predictors.
- Benjamini–Hochberg false-discovery-rate correction will be reported as a hotspot-label sensitivity analysis.

### Out of scope

- Causal claims about socioeconomic conditions, crime, policing, or individual behavior.
- Prediction at the individual arrest level.
- Use of arrestee race, sex, or age as tract predictors.
- Deep learning, neural networks, and extensive algorithm searches unrelated to course content.
- A production deployment or real-time crime-prediction system.
- Random Forest as a main model; the project prioritizes models documented in the CS655 notes.

## 3. Data Sources and Analytic Unit

### Inputs

| Input | Location | Use |
|---|---|---|
| 2025 NYPD arrests within the historic file | `NYPD_Arrests_Data_(Historic)_20261116.csv` | Event coordinates and arrest dates |
| NYC 2020 census tracts | `2020_Census_Tracts_20261116.csv` | Geometry, GEOID, borough, NTA |
| Prepared ACS features | `outputs/acs_2020_2024_nyc_20261118/acs_2020_2024_nyc_tract_features.csv` | Model predictors and ACS quality fields |
| ACS data dictionary | `outputs/acs_2020_2024_nyc_20261118/acs_2020_2024_nyc_tract_data_dictionary.csv` | Definitions, source tables, units, caveats |

Supporting course documents are `/Users/sunnyyueh/Downloads/CS655_note.pdf` and `/Users/sunnyyueh/Downloads/Monroe_CS655_Project_Scope.pdf`. The prior project is `Final Project_Sunny.pdf`.

### Analytic unit

Each observation is one 2020 census tract identified by an 11-character text `GEOID`. The target-construction table contains all 2,325 NYC tracts. The supervised modeling cohort contains the 2,243 tracts with `total_population > 0`; partially missing nonstructural ACS values are imputed inside each training fold.

Known source facts that must be reproduced in the data audit:

- 2,325 unique tract GEOIDs in the ACS feature file.
- 278,953 arrests dated in calendar year 2025.
- 82 zero-population tracts.
- 155 tracts with at least one missing selected ACS estimate before modeling rules are applied.

## 4. Data Flow and Validation

### Arrest processing

1. Read only required arrest columns in chunks because the source file contains more than six million rows.
2. Parse `ARREST_DATE` and retain `2025-01-01` through `2025-12-31`.
3. Validate that latitude and longitude are numeric and fall within longitude `[-74.30, -73.65]` and latitude `[40.45, 40.95]` before geometry creation.
4. Create point geometry in `EPSG:4326`.
5. Read tract WKT geometry from `the_geom`, preserve `GEOID` as text, and set `EPSG:4326`.
6. Spatially join arrest points to tract polygons with the `within` predicate.
7. Audit unmatched points. A match rate below 99.5% is a pipeline failure requiring investigation; otherwise unmatched records are counted, reported, and excluded.
8. Aggregate matched arrests by `GEOID`, left-join to all tracts, and fill absent counts with zero.
9. Assert that the sum of tract counts equals the number of matched arrest points.

### ACS processing

- Require unique 11-character GEOIDs and an exact one-to-one geometry join.
- Preserve the 13 substantive feature estimates and borough identifier.
- Preserve margin-of-error columns for quality reporting, not modeling.
- Treat `GEOID`, `nta_name`, `tract_label`, `acs_vintage`, and `estimate_period` as identifiers or metadata, never numeric predictors.
- Reject negative population, income, or rent estimates; percentages outside `[0, 100]`; and Gini values outside `[0, 1]` after documented missing-value codes have been converted to nulls.
- Exclude zero-population tracts from supervised models because their residential socioeconomic estimates are structurally absent or not meaningful.
- Median-impute remaining numeric missing values within each training fold and add missingness indicators.

### Feature transformations

Apply these deterministic transforms before standardization:

- `log1p(total_population)`
- `log1p(median_household_income_usd)`
- `log1p(median_gross_rent_usd)`

Keep percentages, median age, and Gini index on their documented scales. Standardize all numeric features inside the model pipeline. One-hot encode borough with one reference category. For PCR, apply PCA only to standardized numeric ACS features and pass borough indicators through without PCA.

## 5. Target Construction

### Primary count target

For tract \(i\), let \(c_i\) be its 2025 arrest count. Construct a row-standardized Queen-contiguity weights matrix. Include the focal tract in the Gi* statistic. If Queen contiguity creates islands, project tract centroids to `EPSG:2263`, add the single nearest tract only for each island, and report how many were repaired.

Compute local Getis–Ord Gi* with 999 permutations and random seed 42. The primary continuous outcome is the analytic standardized Gi* score:

\[
y_i^{\mathrm{reg}} = z_i^{Gi^*}.
\]

The primary binary outcome is:

\[
y_i^{\mathrm{class}} = \mathbb{1}\{z_i^{Gi^*} > 1.96\}.
\]

The report will also show the permutation p-value and a Benjamini–Hochberg FDR-adjusted hotspot label. The FDR label is a sensitivity result, not the primary classification target.

### Population-adjusted sensitivity target

For populated tracts, calculate:

\[
r_i = 1000 \times \frac{c_i}{\mathrm{population}_i}.
\]

Restrict the geometry to populated tracts, reconstruct Queen-contiguity weights with the same row-standardization and island-repair rules, and compute Gi* from \(r_i\). Exclude `total_population` from models for this target because it is the rate denominator. Report the sensitivity as a robustness analysis, with explicit warnings about residential population, daytime activity, and unstable rates in small-population tracts.

### Spatial-weights sensitivity

Repeat the count-based Gi* computation with a row-standardized 8-nearest-neighbor weights matrix. Compare:

- correlation between Queen and KNN Gi* z-scores;
- overlap of hotspot labels;
- changes in the three most important or most stable predictors.

## 6. Experimental Design

### Leakage control

Random tract splits are expected to be optimistic because nearby tracts share spatial context and Gi* targets. The primary evaluation therefore uses nested grouped cross-validation with `nta_name` as the grouping variable. If a modeling tract has a missing NTA name, assign it the unique group `UNASSIGNED_<GEOID>` rather than merging unrelated tracts:

- Outer loop: 5-fold `GroupKFold` for unbiased performance estimates and out-of-fold predictions.
- Inner loop: 4-fold `GroupKFold` for hyperparameter selection.
- All imputation, missingness indicators, standardization, one-hot encoding, PCA, and feature selection are fit inside the relevant training fold.
- No outer-test-fold information may influence preprocessing, hyperparameters, classification thresholds, or feature selection.

Run ordinary shuffled 5-fold cross-validation as a labeled diagnostic benchmark only. The report must not use random-CV results as the headline estimate.

### Regression baselines and approaches

1. **Mean-only baseline:** Predict the outer-training-fold mean Gi* score.
2. **Full OLS:** Fit all preprocessed ACS features and borough controls.
3. **Forward-BIC OLS:** Keep borough controls in every candidate model. Add candidate numeric predictors one at a time by the largest BIC improvement; stop when no addition reduces BIC. Perform selection independently inside each outer training fold.
4. **Ridge:** Tune \(\alpha\) over 40 log-spaced values from \(10^{-4}\) to \(10^4\).
5. **Lasso:** Tune \(\alpha\) over 40 log-spaced values from \(10^{-4}\) to \(10^1\).
6. **Elastic Net:** Tune \(\alpha\) over the Lasso grid and `l1_ratio` over `[0.10, 0.25, 0.50, 0.75, 0.90]`.
7. **PCR:** Tune the number of retained numeric components over `[2, 4, 6, 8, 10, 12, 13]`; append borough controls after PCA.

This provides three meaningful comparison families: classical full/subset linear modeling, coefficient regularization, and unsupervised dimension reduction followed by regression.

### Classification

1. **Prevalence baseline:** Assign every tract the training-fold hotspot prevalence as its probability.
2. **Logistic regression:** Use L2-regularized logistic regression and tune \(C\) over 13 log-spaced values from \(10^{-3}\) to \(10^3\).
3. **Class-weight sensitivity:** Refit the selected pipeline with `class_weight="balanced"` and compare recall, precision, PR-AUC, Brier score, and calibration.

Use continuous probabilities for primary evaluation. If a class label is required for precision, recall, and F1, select the threshold that maximizes F1 using inner-fold predictions only.

### Exploratory unsupervised analysis

Use standardized ACS numeric features, excluding population size, identifiers, outcomes, and borough labels.

- Fit K-Means for \(K=2,\ldots,6\); choose the descriptive solution using silhouette score and elbow behavior.
- Fit full-covariance GMMs for \(K=2,\ldots,6\); select the descriptive solution using BIC, with AIC shown as a secondary criterion.
- Compare K-Means hard assignments with GMM posterior uncertainty.
- Describe cluster feature profiles and map cluster membership.
- Compare hotspot prevalence across clusters without treating clusters as causal explanations.

If schedule pressure occurs, supervised modeling, spatial evaluation, and report interpretation take priority over this exploratory section.

## 7. Model Theory and Interpretation Requirements

For every main model, the report must cover the mathematical objective, assumptions, training or optimization, tuned hyperparameters, expected behavior, and interpretation.

### OLS and subset selection

- Present the squared-error objective and normal-equation solution.
- Discuss linearity, independent errors, homoscedasticity, residual normality for inference, and multicollinearity.
- Explain that spatial residual dependence violates ordinary independence assumptions.
- Use residual-versus-fitted, Q–Q, scale-location, leverage/Cook's-distance, VIF, and Moran's I diagnostics.
- Use HC3 standard errors for heteroscedasticity-aware descriptive intervals, while stating that HC3 does not solve spatial dependence.
- Explain BIC as a fit-complexity tradeoff and report feature-selection frequency across outer folds.

### Ridge, Lasso, and Elastic Net

- Give the L2, L1, and mixed-penalty objectives.
- Explain standardization, shrinkage, sparsity, correlated-feature behavior, and the bias–variance tradeoff.
- Compare standardized coefficient magnitude and sign across folds.
- Report nonzero-feature frequency for Lasso and Elastic Net.
- Do not interpret a coefficient being set to zero as proof that the feature is irrelevant in a causal sense.

### PCR

- Explain centering, SVD/PCA, eigenvalues, loadings, scores, and explained-variance ratio.
- Emphasize that PCA ignores the response.
- Show a scree plot, cumulative explained variance, selected component count, and loadings for the first components.
- Compare predictive performance with interpretability loss relative to original-feature models.

### Logistic regression

- Present the logit link, Bernoulli likelihood, log loss, and numerical optimization.
- Interpret exponentiated standardized coefficients as odds ratios for a one-standard-deviation predictor increase, conditional on other features.
- Discuss class imbalance, threshold dependence, discrimination, and calibration.
- Avoid causal wording.

### K-Means and GMM

- Explain the K-Means within-cluster sum-of-squares objective and sensitivity to scale, initialization, and cluster shape.
- Explain GMM latent membership, Gaussian components, covariance structure, EM optimization, and probabilistic assignments.
- State that socioeconomic tracts need not form true natural clusters.

## 8. Evaluation and Statistical Reporting

### Regression metrics

- RMSE: headline measure, sensitive to large Gi* errors.
- MAE: robust complementary measure.
- \(R^2\): variance explained relative to the mean baseline.
- Spearman correlation: rank agreement between predicted and observed Gi*.
- Moran's I of out-of-fold residuals: remaining spatial structure.

Report outer-fold mean, standard deviation, and pooled out-of-fold score. Use paired outer-fold metric differences when discussing whether a model consistently improves on another; do not claim meaningful improvement from a tiny average difference alone.

### Classification metrics

- PR-AUC: headline measure because hotspots may be uncommon.
- ROC-AUC: ranking performance across thresholds.
- Precision, recall, and F1 at the inner-selected threshold.
- Log loss and Brier score for probability quality.
- Calibration curve and calibration intercept/slope.
- Confusion matrix aggregated from out-of-fold predictions.

### Spatial interpretation

Produce maps of observed Gi*, out-of-fold predicted Gi*, residuals, hotspot probability, false positives, and false negatives. Compare aggregate metrics with mapped patterns so that a low RMSE is not assumed to imply geographically accurate hotspot recovery.

## 9. Required Figures and Tables

### Figures

1. End-to-end study workflow.
2. 2025 arrest counts by tract.
3. Count-based Gi* z-scores and primary hotspot labels.
4. ACS predictor correlation heatmap.
5. OLS diagnostic panel.
6. Ridge/Lasso/Elastic Net coefficient comparison and selection stability.
7. PCA scree plot and first-component loading plot.
8. Observed versus out-of-fold predicted Gi* maps for OLS, best regularized model, and PCR.
9. Out-of-fold residual maps and residual Moran's I comparison.
10. Logistic ROC, precision–recall, and calibration curves.
11. Hotspot false-positive and false-negative map.
12. Count-versus-rate and Queen-versus-KNN sensitivity comparison.
13. Optional K-Means/GMM tract-profile maps and cluster-profile plot.

### Tables

1. Data sources, years, unit of analysis, and sample counts.
2. ACS variables, units, transformations, expected relationship, and caveats.
3. Model objective, assumptions, hyperparameters, and interpretation.
4. Grouped-CV regression performance.
5. Random-CV versus grouped-CV performance gap.
6. Coefficients and selection frequency across outer folds.
7. Logistic classification and calibration performance.
8. Count/rate, Queen/KNN, and FDR sensitivity results.

## 10. Report Structure

### Abstract

One paragraph covering the problem, 2020–2024 ACS and 2025 NYPD data, Gi* targets, compared models, headline results, spatial diagnostic, and main limitation. Write this section last.

### 1. Introduction

- Explain why spatial concentrations of arrests matter for resource allocation and urban analysis.
- Distinguish arrests from crimes and resident offending.
- Identify the gap in treating nearby tracts as independent observations.
- State the four research questions, project objective, contributions, and approach summary.

### 2. Preliminary / Background

- Explain local Getis–Ord Gi* and spatial weights.
- Introduce OLS assumptions and multicollinearity.
- Explain BIC subset selection, regularization, PCA/PCR, logistic regression, and class imbalance.
- Explain why spatially grouped validation is necessary.

### 3. Data

- Describe all three sources, geography, periods, and the tract-level join.
- Present the 2025 arrest audit and ACS missingness/MOE audit.
- Define each feature transformation and analytic cohort.
- Discuss arrests-versus-crime and ACS 5-year-estimate limitations before modeling.

### 4. Methodology

- Define count/rate targets and Queen/KNN weights.
- Present each model objective, assumptions, optimization, hyperparameters, and pipeline.
- Describe nested NTA-grouped CV, leakage prevention, metrics, residual Moran's I, and sensitivity analyses.

### 5. Experiments and Results

1. Descriptive spatial patterns and feature correlations.
2. OLS and BIC-selected OLS diagnostics.
3. Regularized regression comparison.
4. PCR performance and loadings.
5. Grouped-CV model comparison and mapped residuals.
6. Logistic classification, calibration, and mapped errors.
7. Count/rate, weights, FDR, and optional clustering sensitivity results.

### 6. Discussion

- Explain why models differ using theory, not only scores.
- Evaluate whether regularization stabilizes correlated ACS predictors.
- Evaluate whether PCA reduces collinearity at an interpretation cost.
- Reconcile global metrics with spatial residual patterns.
- Discuss model failures, overfitting evidence, result stability, and cases where a simpler model is preferable.
- Separate predictive associations from causal explanations.

### 7. Conclusion

Answer each research question directly, identify the most defensible model rather than merely the numerically best one, summarize spatial limitations, and propose future work using daytime population, land use, exposure, and spatial regression.

### References

Cite ACS, NYC Open Data, PySAL, scikit-learn, Getis and Ord, statistical-learning sources, and all external implementation guidance using one consistent citation style.

## 11. Codebase Architecture

```text
Monroe ML Project/
├── README.md
├── pyproject.toml
├── config/
│   └── project.yaml
├── data/
│   ├── raw/                 # documented local paths; large files ignored
│   ├── interim/
│   └── processed/
├── src/monroe_ml/
│   ├── __init__.py
│   ├── config.py            # typed configuration and path validation
│   ├── data.py              # chunked arrests, tracts, ACS loading
│   ├── spatial.py           # spatial join, weights, Gi* targets
│   ├── features.py          # cohorts, transforms, sklearn preprocessors
│   ├── models.py            # model grids and forward-BIC estimator
│   ├── evaluation.py        # nested grouped CV, metrics, OOF predictions
│   ├── diagnostics.py       # residual tests, Moran's I, stability summaries
│   ├── clustering.py        # optional K-Means and GMM analysis
│   ├── visualization.py     # tables, plots, maps
│   └── experiment.py        # reproducible orchestration
├── scripts/
│   ├── build_dataset.py
│   ├── run_regression.py
│   ├── run_classification.py
│   ├── run_sensitivity.py
│   └── make_report_assets.py
├── tests/
│   ├── test_data.py
│   ├── test_spatial.py
│   ├── test_features.py
│   ├── test_models.py
│   └── test_evaluation.py
├── notebooks/
│   └── 01_eda.ipynb        # exploration only; no required pipeline logic
├── artifacts/
│   ├── metrics/
│   ├── predictions/
│   ├── figures/
│   └── tables/
└── report/
    ├── main.tex
    ├── references.bib
    └── sections/
```

Core logic must live in `src/`, not in one notebook. Configuration controls file paths, seeds, years, spatial weights, CV folds, and hyperparameter grids. Every run writes a configuration snapshot and machine-readable metrics.

Large raw data files must not be committed to GitHub. The README must give download or placement instructions and the commands needed to reproduce processed tract-level artifacts.

## 12. Error Handling and Testing

### Required validation failures

The pipeline must stop with a clear error if:

- required input columns are absent;
- GEOIDs are duplicated or malformed;
- tract and ACS GEOID sets do not match;
- the 2025 date filter produces a count different from the audited source count without an explicit source-version change;
- arrest coordinate validity or spatial-join match rate falls below the specified threshold;
- aggregated tract counts do not sum to matched points;
- the spatial weights matrix retains unhandled islands;
- model folds overlap in NTA groups;
- a fitted preprocessing step receives outer-test data during training.

### Tests

- Unit tests use tiny synthetic tables and polygons for date filtering, GEOID preservation, zero-count tracts, point-in-polygon joins, rates, island repair, and deterministic Gi* construction.
- Pipeline tests verify training-fold-only imputation, scaling, PCA, and selection.
- Evaluation tests verify disjoint NTA groups, complete out-of-fold coverage, metric calculations, and reproducibility with seed 42.
- An integration test runs the end-to-end pipeline on a small sampled fixture.
- A final smoke test runs the full pipeline and confirms that all required tables and figures are created without overwriting raw inputs.

## 13. Limitations and Ethics

The report must discuss all of the following:

- Arrests reflect reported incidents, enforcement policy, police presence, discretionary practices, and data recording—not all crimes.
- Event coordinates do not identify where an arrested person lives.
- ACS 2024 five-year estimates pool 2020–2024 and contain sampling uncertainty.
- Ecological fallacy prevents tract associations from describing individuals.
- Cross-sectional prediction does not establish causality.
- Gi* labels depend on spatial-weights choice, significance threshold, and neighboring outcomes.
- Nearby observations and the Gi* label construction complicate independence assumptions.
- Resident-population rates misrepresent daytime exposure in business, tourist, airport, park, and transportation tracts.
- Modifiable areal unit effects and tract boundary choices may affect findings.
- Model maps must not be presented as operational recommendations for increased enforcement.

## 14. Schedule

| Date | Deliverable |
|---|---|
| Nov 18 | Lock design, repository structure, environment, and data validation rules |
| Nov 19 | Build and test tract-level arrest dataset and Gi* targets |
| Nov 20 | Complete EDA, ACS quality audit, and preprocessing pipeline |
| Nov 21 | Complete OLS, forward-BIC, diagnostics, and baseline results |
| Nov 22 | Complete Ridge, Lasso, Elastic Net, and coefficient-stability results |
| Nov 23 | Complete PCR, PCA figures, and interpretation |
| Nov 24 | Complete logistic classification, calibration, and mapped errors |
| Nov 25 | Complete grouped evaluation and required sensitivity analyses |
| Nov 26 | Complete optional K-Means/GMM if required analyses are stable; freeze results |
| Nov 27 | Draft full English report and generate final tables/figures |
| Nov 28 | Reproduce from clean environment, revise discussion, proofread, and check citations |
| Nov 29 | Final PDF/GitHub audit and submission before 11:59 PM |

## 15. Acceptance Criteria

The final project is complete only when:

1. All required data audits pass and the tract-level modeling dataset is reproducible.
2. At least three meaningful supervised approaches are compared on identical grouped outer folds.
3. All preprocessing and tuning occur inside training folds.
4. Regression results include RMSE, MAE, \(R^2\), rank correlation, and residual Moran's I.
5. Classification results include PR-AUC, ROC-AUC, precision, recall, F1, log loss, Brier score, calibration, and mapped errors.
6. Results include out-of-fold maps and at least the required count/rate and Queen/KNN sensitivity analyses.
7. The report explains mathematical objectives, assumptions, optimization, hyperparameters, evaluation, performance differences, and limitations for each model family.
8. Claims consistently distinguish arrest concentration from crime and avoid causal or individual-level conclusions.
9. The repository contains modular source code, tests, configuration, README instructions, and no committed large raw data.
10. The English PDF follows the required Abstract, Introduction, Background, Data, Methodology, Experiments and Results, Discussion, Conclusion, and References structure.
