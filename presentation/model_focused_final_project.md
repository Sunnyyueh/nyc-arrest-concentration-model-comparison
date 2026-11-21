# NYC Arrest Hotspot Model Comparison

## Slide 1 - Explaining and Predicting Spatial Concentrations of Arrests in New York City

**Subtitle:** A comparison of linear, regularized, dimension-reduction, and classification models

**Meta:** Sunny Yueh, CS655 Final Project, November 2026

**Speaker notes:** This project asks whether census-tract characteristics can help predict where arrests are spatially concentrated in New York City. I focus on comparing models and understanding why their results differ. I will keep the data description brief and spend most of the presentation on validation, tuning, predictive performance, coefficient behavior, and model limitations.

## Slide 2 - Research Question and Target

**Question:** How well can ACS socioeconomic and housing characteristics predict the spatial concentration of 2025 arrests across New York City census tracts?

**Target:** Local Getis-Ord Gi* z-score from tract arrest counts and Queen-contiguity neighbors.

**Visible explanation:** A large positive Gi* value means that a tract belongs to a local concentration of high arrest counts. Gi* is the outcome to predict. It does not explain why the concentration exists.

**Asset:** `artifacts/figures/gi_zscore_map.png`

**Source note:** NYC Open Data arrest records and 2020 Census Tracts; author calculation.

**Speaker notes:** The outcome is not the arrest count by itself. I use Local Getis-Ord Gi* to measure whether a tract is part of a local concentration of high counts. The statistic uses each tract and its Queen-contiguity neighbors, so it incorporates nearby patterns. This map shows positive concentrations in red and negative values in blue. The model tries to predict the continuous Gi* z-score. A secondary classifier later uses Gi* greater than 1.96, but the regression comparison remains the main analysis.

## Slide 3 - Data and Modeling Variables

**Source sentence:** I combined 2025 NYPD arrest locations, 2020 census-tract boundaries, and 2020-2024 ACS five-year estimates.

**Statistics:**

- 278,953 valid 2025 arrest records
- 2,325 census tracts with exact ACS matches
- 2,243 modeling tracts after excluding zero-population tracts
- 13 ACS predictors and 14 Gi* hotspots

**Visible caveat:** Arrest records describe recorded enforcement events, not all crime or resident behavior.

**Speaker notes:** The unit of analysis is one census tract. I assigned almost all valid 2025 arrest points to tract polygons, then joined the tracts to ACS estimates by GEOID. The supervised sample contains 2,243 populated tracts and 13 ACS predictors. The predictors describe population, income, employment, education, housing, commuting, vehicle access, rent, and inequality. This is the only data-focused slide. The main limitation to remember is that residential ACS characteristics do not measure land use, visitors, daily population flows, or policing decisions.

## Slide 4 - Nested Grouped Validation

**Outer stage:** Five NTA-grouped folds for model evaluation

**Inner stage:** Three grouped folds for tuning Ridge, Lasso, Elastic Net, and PCR

**Training pipeline:** Median imputation, standardization, feature selection or PCA, and model fitting

**Output:** Pooled out-of-fold RMSE, MAE, and R-squared

**Speaker notes:** I grouped folds by Neighborhood Tabulation Area so that tracts from the same NTA stay together. This creates a harder and more credible test than randomly dividing nearby tracts. Within each outer training set, I ran another grouped search for the regularized models and PCR. Imputation, standardization, Forward-BIC selection, and PCA all occur inside the training data. The untouched outer fold supplies the evaluation prediction. After evaluation, I fit models on all tracts only to describe coefficients and selected variables, not to report test performance.

## Slide 5 - Models Compared

**Mean Baseline:** Tests whether the predictors improve on a constant prediction.

**Full OLS:** Provides an interpretable coefficient benchmark.

**Forward-BIC OLS:** Adds predictors only when they reduce BIC, which penalizes model size.

**Ridge:** Applies continuous L2 shrinkage while retaining all predictors.

**Lasso:** Applies an L1 penalty that can set coefficients exactly to zero.

**Elastic Net:** Combines L1 sparsity with L2 stabilization.

**PCR:** Predicts from orthogonal principal components instead of the original variables.

**Speaker notes:** Each model answers a different question. The mean baseline shows whether the ACS features add predictive value at all. Full OLS gives a familiar coefficient reference. Forward-BIC and Lasso produce sparse models through different mechanisms. Ridge keeps all predictors but reduces unstable coefficient magnitudes. Elastic Net combines sparsity with stabilization when predictors overlap. PCR removes collinearity by rotating the feature space, although its components maximize variation in the predictors rather than variation related to Gi*. Comparing these models matters more than choosing one algorithm in isolation.

## Slide 6 - Tuning and Model Complexity

| Model | Values tested | Complexity control | Full-data descriptive fit |
| --- | --- | --- | --- |
| Ridge | alpha: 0.1, 1, 10, 100 | L2 penalty strength | alpha = 100 |
| Lasso | alpha: 0.001, 0.01, 0.05, 0.1 | L1 penalty strength | alpha = 0.01 |
| Elastic Net | alpha: 0.001, 0.01, 0.05, 0.1; rho: 0.25, 0.50, 0.75 | penalty strength and L1/L2 mix | alpha = 0.05; rho = 0.50 |
| PCR | components: 4, 6, 8, 10, 12 | retained dimensions | 12 components |

**Visible note:** Outer-fold settings may differ because every training sample contains different NTAs.

**Speaker notes:** Alpha controls the amount of shrinkage for Ridge and Lasso. Elastic Net adds rho, which determines the balance between L1 and L2 penalties. PCR tunes the number of retained components. I selected these settings separately inside every outer training fold. The full-data values shown here are descriptive and help explain the final fitted models. They are not reused as test results. This distinction matters because tuning once on the full dataset would allow information from the evaluation folds to influence the model choice.

## Slide 7 - Overall Model Performance

| Model | RMSE | R-squared | Complexity |
| --- | ---: | ---: | --- |
| Forward-BIC OLS | 0.433 | 0.169 | 2 predictors |
| Elastic Net | 0.433 | 0.168 | 4 nonzero coefficients |
| Mean Baseline | 0.476 | -0.007 | 1 mean |

**Callout:** The exact RMSE difference between the two leading models is 0.00017.

**Asset:** `artifacts/figures/regression_metrics.png`

**Speaker notes:** Forward-BIC OLS has the lowest pooled out-of-fold RMSE, but Elastic Net is almost identical. Both improve on the mean baseline by about nine percent. The other feature-based models also beat the baseline, although their differences are small. The best R-squared is about 0.17, so the models capture some tract-level signal but leave most Gi* variation unexplained. I treat Forward-BIC and Elastic Net as practically tied. Reporting one as a clear winner would place too much meaning on the third decimal place.

## Slide 8 - Fold-to-Fold Stability

**Takeaway:** Fold variation is much larger than the gap between the two leading models.

**Details:**

- Forward-BIC fold RMSE standard deviation: 0.052
- Elastic Net fold RMSE standard deviation: 0.051
- Model rankings change slightly when the held-out NTAs change

**Asset:** `artifacts/figures/regression_fold_rmse.png`

**Speaker notes:** Each blue point represents one outer-fold RMSE, while the orange diamond shows pooled out-of-fold RMSE. Fold 1 is difficult for every model and Fold 3 is generally easier. The spread within a model is much larger than the 0.00017 gap between Forward-BIC and Elastic Net. PCR performs best in one fold, and the leading model changes slightly in other folds. This supports the practical-tie conclusion and shows why grouped validation provides more information than a single average score.

## Slide 9 - Selection and Coefficient Shrinkage

**Forward-BIC full fit:** No vehicle available and poverty

**Outer-fold selection:** No vehicle 5/5; poverty 3/5; unemployment 2/5; log population 1/5

| Predictor | Full OLS | Forward-BIC | Ridge | Lasso | Elastic Net |
| --- | ---: | ---: | ---: | ---: | ---: |
| No vehicle available | 0.165 | 0.179 | 0.143 | 0.160 | 0.146 |

**Visible caveat:** Predictive association, not a causal effect.

**Asset:** `artifacts/figures/forward_bic_selection_frequency.png`

**Speaker notes:** No vehicle available is the most stable Forward-BIC predictor because it appears in all five outer training samples. Poverty, unemployment, and log population alternate across folds, which is reasonable because several socioeconomic measures overlap. The standardized no-vehicle coefficient stays positive across OLS, Ridge, Lasso, and Elastic Net. Ridge reduces coefficient magnitudes without removing variables. Lasso and Elastic Net can produce exact zeros. Forward-BIC makes a discrete selection. Stability across these methods supports predictive usefulness, but it does not establish a behavioral or causal effect.

## Slide 10 - Prediction Errors and Spatial Residuals

**Takeaway:** Forward-BIC OLS follows the center of the Gi* distribution but underpredicts extreme positive values.

**Residual definition:** Observed Gi* minus out-of-fold predicted Gi*

**Legend:** Red = underprediction; blue = overprediction

**Assets:** `artifacts/figures/best_model_scatter.png`; `artifacts/figures/best_model_residual_map.png`

**Visible caveat:** The residual map is descriptive and does not replace a formal spatial-autocorrelation test.

**Speaker notes:** The scatter plot shows strong regression toward the mean. Predictions remain near the center even when observed Gi* values exceed two or three. This explains why the overall RMSE can look reasonable while the model misses the rare tracts most relevant to hotspot analysis. The map places those out-of-fold errors in space. Positive residuals appear in red because observed concentration is higher than predicted. Blue tracts are overpredictions. Spatial clustering may remain in the errors, but I did not run a formal Moran's I test on the residuals.

## Slide 11 - Secondary Hotspot Classifier

**Class balance:** 14 positive tracts out of 2,243

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced Logistic Regression | 0.821 | 0.046 | 0.018 | 0.714 | 0.036 |

**Visible interpretation:** The model ranks hotspots better than random, but the 0.5 threshold produces too many false positives.

**Speaker notes:** I treat classification as a secondary exploratory task because only 14 tracts meet the Gi* greater than 1.96 definition. Balanced class weights help the model pay attention to the rare positive class. ROC-AUC is 0.821, but PR-AUC is only 0.046. At a 0.5 threshold, recall reaches 0.714, meaning the model identifies 10 of the 14 hotspots. Precision is only 0.018 because 533 non-hotspots also receive positive labels. Ranking has some value, but the default classification rule is not precise enough for practical use.

## Slide 12 - Conclusions and Limitations

**Main result:** Forward-BIC OLS and Elastic Net reach essentially the same out-of-fold error.

**Quantitative takeaway:** RMSE 0.433 compared with 0.476 for the mean baseline; about 17% of out-of-fold Gi* variation explained.

**Limitations:**

- The ACS variables describe residents rather than land use, transit hubs, institutions, visitors, or daytime population.
- Linear models underpredict rare positive Gi* extremes, and residual spatial dependence may remain.
- Arrest records reflect recorded events and institutional decisions.

**Responsible use:** These results should not guide enforcement or label communities as dangerous.

**Speaker notes:** The main conclusion is not that one algorithm dominates. Forward-BIC reaches the lowest RMSE with two predictors, while Elastic Net reaches nearly the same performance through shrinkage and sparsity. The limited R-squared and the residual plots show that residential ACS variables cannot explain many high-concentration locations. A stronger next version would add land use, transit, institutional locations, and daytime population, then test residual spatial autocorrelation. Finally, arrest data reflect both events and enforcement decisions, so this analysis is best understood as a model-comparison exercise rather than a public-safety scoring system.
