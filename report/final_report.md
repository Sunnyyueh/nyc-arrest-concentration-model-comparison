# Explaining and Predicting Spatial Concentrations of Arrests in New York City

**A Comparison of Linear, Regularized, Dimension-Reduction, and Classification Models**

Sunny Yueh
CS655 Final Project
November 2026

[[PAGEBREAK]]

## Abstract

This project asks whether census-tract socioeconomic and housing characteristics can help predict where arrests are spatially concentrated in New York City. I combined 278,953 geocoded NYPD arrest records from 2025 with 2020 census-tract boundaries and 13 predictors from the 2020–2024 American Community Survey (ACS) five-year estimates. After assigning arrest points to tracts, I calculated Local Getis–Ord Gi* z-scores from tract counts. The main analysis compares a mean-only baseline, full ordinary least squares (OLS), Forward-BIC OLS, Ridge, Lasso, Elastic Net, and principal-components regression (PCR). Logistic regression is used as a secondary model for the rare tracts with Gi* greater than 1.96.

I evaluated the regression models with five outer folds grouped by Neighborhood Tabulation Area (NTA). Within each outer training set, Ridge, Lasso, Elastic Net, and PCR were tuned again with three grouped inner folds. Forward-BIC OLS had the lowest out-of-fold RMSE (0.433) and used two predictors in the full-data descriptive fit: no vehicle available and poverty. Elastic Net was effectively tied with it (RMSE 0.433). Both improved on the mean baseline (RMSE 0.476), but the difference between the two best models was much smaller than fold-to-fold variation. The largest and most stable positive coefficient was the percentage of households with no vehicle available. Collinearity was noticeable but not extreme: the largest variance inflation factor was 5.30, and the standardized condition number was 33.26. The hotspot classifier achieved ROC-AUC 0.821 but precision of only 0.018 at a 0.5 threshold. These results show a limited tract-level predictive association. They do not identify causal effects, resident behavior, or an unbiased measure of all crime.

## 1. Introduction

Arrest events are not evenly distributed across New York City. A tract containing a transit hub, commercial corridor, courthouse, entertainment district, or other high-activity location may record many more arrests than a mainly residential tract. Raw counts show where arrests were recorded, but they do not show whether a high count is isolated or part of a larger local concentration. I therefore use Local Getis–Ord Gi* to construct a neighborhood-aware outcome.

The main question is: **How well can ACS socioeconomic and housing characteristics predict the spatial concentration of 2025 arrests across New York City census tracts?** I also ask whether a logistic model can distinguish the small number of tracts classified as high-arrest hotspots.

The project is organized around model comparison rather than a single winning score. OLS gives a direct coefficient baseline. Forward BIC and Lasso provide two different forms of variable selection. Ridge and Elastic Net show how continuous shrinkage changes correlated coefficients. PCR tests whether replacing the original variables with orthogonal components improves prediction. Every regression model is evaluated against a mean-only baseline, and the main tuned-model results come from nested grouped cross-validation.

The term **arrest** is important. The NYPD file records enforcement events, not every crime that occurred. Counts can reflect policing practices, geocoding decisions, land use, daytime population, and reporting systems. For that reason, this report does not describe arrest concentration as the criminal behavior of tract residents.

[[PAGEBREAK]]

## 2. Preliminary Background

### 2.1 Spatial concentration with Local Getis–Ord Gi*

Let c_i be the 2025 arrest count in tract i, and let w_ij be the spatial weight between tracts i and j. I used Queen contiguity, so polygons are neighbors when they share an edge or a vertex. The weights are row-standardized, and the focal tract is included for Gi*. The statistic compares the weighted count around tract i with what would be expected from the citywide distribution:

> Equation 1. Gi*_i = [Σ_j w_ij c_j − x̄ Σ_j w_ij] / [S times a weight-dependent standardization term].

A large positive z-score indicates that a tract is part of a local concentration of high arrest counts. I use z > 1.96 for the secondary hotspot label. Gi* constructs the target; it does not explain why the spatial pattern exists.

### 2.2 OLS, a mean baseline, and prediction error

For tract i, x_i contains the standardized ACS predictors and y_i is the Gi* z-score. OLS estimates an intercept β_0 and coefficient vector β by minimizing residual sum of squares:

> Equation 2. β_hat_OLS = arg min_β Σ_i [y_i − (β_0 + x_i^T β)]².

I compare OLS with a model that always predicts the training-set mean. This baseline is intentionally simple. If a fitted model cannot improve on it for held-out NTAs, the additional coefficients have little predictive value. OLS is also useful for interpretation, although the usual independent and constant-variance error assumptions are not fully realistic for a spatially constructed outcome.

RMSE, MAE, and R² summarize prediction error. RMSE gives more weight to large misses, while MAE is less affected by a few extreme tracts. R² compares a model with mean prediction. The standard deviation of outer-fold RMSE is reported because small differences in pooled RMSE can otherwise look more decisive than they are.

### 2.3 Forward selection with BIC

Forward-BIC OLS begins with an intercept and considers adding one unused predictor at a time. At each step, it adds the predictor that produces the lowest Bayesian Information Criterion. Selection stops when no remaining predictor lowers BIC. Because BIC penalizes model size, the resulting model can be much smaller than full OLS.

Selection is repeated inside each outer training fold. This detail matters: selecting variables once on the full dataset before cross-validation would allow the test folds to influence the model. I also fit Forward-BIC OLS once on all tracts after evaluation, but that full-data fit is used only to describe selected variables and coefficients.

### 2.4 Ridge, Lasso, and Elastic Net

Regularization changes the OLS objective by penalizing coefficient magnitude. Ridge uses an L2 penalty:

> Equation 3. arg min_β [RSS + α Σ_j β_j²].

Ridge usually keeps every predictor but reduces coefficient magnitude. Lasso uses an L1 penalty:

> Equation 4. arg min_β [RSS + α Σ_j |β_j|].

The L1 penalty can set coefficients exactly to zero. Elastic Net combines the two penalties:

> Equation 5. arg min_β [RSS + α {ρ Σ_j |β_j| + (1−ρ)/2 Σ_j β_j²}].

The regularization strength α controls shrinkage, while ρ controls the mix between L1 and L2 penalties. I standardized all predictors before fitting, so the penalty is applied on a comparable scale. A zero Lasso or Elastic Net coefficient means that the variable was not needed by that fitted prediction rule; it does not prove that the variable has no substantive or causal importance.

### 2.5 Principal-components regression

PCR applies principal component analysis to the standardized predictor matrix and then fits OLS to a selected number of component scores. The components are orthogonal, which removes exact multicollinearity and can reduce dimension. However, PCA chooses directions that explain variation in X, not directions that best predict y. A low-variance direction can still matter for arrest concentration, so PCR does not automatically outperform regularized regression.

### 2.6 Logistic regression

For the secondary task, y_i equals one when Gi*_i > 1.96 and zero otherwise. Logistic regression models hotspot log-odds:

> Equation 6. log[p_i/(1−p_i)] = β_0 + x_i^T β.

Only 14 of the 2,243 modeling tracts are hotspots. I therefore report PR-AUC, precision, recall, and F1 in addition to ROC-AUC. The classifier uses balanced class weights so that errors on the rare positive class receive more weight during fitting.

## 3. Data

### 3.1 Sources and analytic unit

The arrest data come from the NYC Open Data **NYPD Arrests Data (Historic)** file [1]. The local file contains 6,264,978 records; I retained records dated January 1 through December 31, 2025. Tract polygons come from NYC's 2020 Census Tracts dataset [2]. The 13 socioeconomic predictors come from the Census Bureau's 2020–2024 ACS five-year estimates [3]. Five-year estimates pool 60 months of survey responses and are designed to support small geographies such as census tracts [4].

The unit of analysis is one 2020 census tract identified by an 11-character GEOID. I kept all 2,325 tracts while constructing the spatial target, including tracts with no assigned arrests. I then excluded 82 zero-population tracts from supervised modeling, leaving 2,243 observations.

[[TABLE:data_audit]]

### 3.2 Variables and preprocessing

The primary target is the continuous Gi* z-score based on arrest counts. The secondary target is the hotspot indicator. The predictors are total population, median age, median household income, unemployment, poverty, bachelor’s degree or higher, foreign-born percentage, public-transit commuting, housing vacancy, renter occupancy, no vehicle available, median gross rent, and the Gini index.

I applied log(1+x) to total population, median household income, and median gross rent because those variables were strongly right-skewed. Missing values were median-imputed. Imputation and standardization were fitted separately inside each training pipeline so that outer test observations could not determine preprocessing values.

### 3.3 Spatial processing and checks

I read the arrest file in chunks rather than loading all six million rows at once. Valid 2025 coordinates were converted to points in EPSG:4326 and joined to tracts with the `within` predicate. Of 278,953 valid 2025 points, 278,930 were assigned to a tract and 23 were unmatched, an assignment rate of 99.992%. The assigned tract counts sum to the matched-point total.

All 2,325 tract GEOIDs matched one ACS row. GEOIDs were read as text to preserve leading zeros, and uniqueness was checked before merging.

[[FIGURE:arrest_count_map.png|Figure 1. Log-transformed 2025 arrest counts by census tract. Counts are highly uneven across the city, which motivates a spatial concentration target.]]

### 3.4 Limits of the data

An arrest location is not always an exact incident address. NYPD documentation notes that records may be geocoded to a street segment, station house, transit stop, or boundary location [5]. ACS estimates have sampling error and cover five years rather than only 2025. Residential population also misses commuters, tourists, venue visitors, and other daytime activity. Finally, both predictors and outcomes are tract aggregates. A tract-level association cannot be transferred to individual residents.

[[PAGEBREAK]]

## 4. Methodology

### 4.1 Regression models and nested grouped validation

I compared seven regression specifications: Mean Baseline, Full OLS, Forward-BIC OLS, Ridge, Lasso, Elastic Net, and PCR. The first three make the baseline and model-selection choices visible. The next three compare different coefficient penalties. PCR represents dimension reduction.

The outer evaluation uses five `GroupKFold` splits based on NTA. Every tract in an NTA stays in the same fold. For Ridge, Lasso, Elastic Net, and PCR, I ran a new three-fold grouped search inside each outer training set. The best inner-fold pipeline was then used once on the untouched outer fold. The final RMSE, MAE, and R² are calculated from these pooled out-of-fold predictions.

This nested design separates tuning from evaluation. Median imputation, standardization, PCA, and model fitting occur inside the training pipeline. Forward BIC is also fitted independently in each outer training set. Full-data models are fitted after evaluation only to produce coefficient and selected-feature summaries.

### 4.2 Tuning grids and optimization

Ridge tested α in {0.1, 1, 10, 100}. Lasso tested α in {0.001, 0.01, 0.05, 0.1}. Elastic Net used the same α grid and ρ in {0.25, 0.5, 0.75}. PCR tested 4, 6, 8, 10, and 12 components. In the descriptive full-data fits, the selected settings were Ridge α=100, Lasso α=0.01, Elastic Net α=0.05 with ρ=0.50, and PCR with 12 components. The outer-fold choices were allowed to differ, which is expected when the training NTAs change.

OLS and Ridge solve convex least-squares problems. Lasso and Elastic Net use coordinate descent. PCR uses PCA followed by OLS. Forward BIC repeatedly fits candidate OLS models and stops when another variable no longer improves BIC.

### 4.3 Collinearity and coefficient comparison

I calculated variance inflation factors on the median-imputed, standardized feature matrix. VIF shows how much the variance of one coefficient can be inflated by linear relationships with the other predictors. I also calculated the condition number of XᵀX after standardization. These diagnostics describe redundancy in the available feature matrix; they do not replace residual checks or make the spatial observations independent.

The coefficient comparison uses the full-data descriptive fits. All values are on the standardized predictor scale. PCR coefficients are back-projected to the original feature space, but the components remain the actual variables used during PCR fitting. Ridge and Lasso paths show how coefficients change over a wide α range.

### 4.4 Secondary hotspot classifier

The logistic classifier uses five NTA-grouped folds, balanced class weights, and C in {0.01, 0.1, 1, 10}. Its current tuning and prediction use the same grouped fold structure rather than a second nested loop. I report it as a secondary exploratory result, and its scores may be mildly optimistic compared with the fully nested regression comparison.

[[FIGURE:gi_zscore_map.png|Figure 2. Local Getis–Ord Gi* z-scores based on 2025 arrest counts and Queen-contiguity neighbors. Red tracts are part of higher-count local concentrations.]]

[[PAGEBREAK]]

## 5. Experiments and Results

### 5.1 Regression performance

[[TABLE:regression]]

Forward-BIC OLS had the lowest pooled RMSE, 0.433, and R² of 0.169. Elastic Net was nearly identical, with an RMSE that rounded to the same value and R² of 0.168. The exact RMSE difference was 0.00017, while their fold RMSE standard deviations were about 0.052 and 0.051. I therefore treat the models as tied for practical purposes.

Both models improved on the mean baseline RMSE of 0.476 by about 9%. The remaining models were also better than the baseline, but only by a modest amount. Full OLS had RMSE 0.436 and R² 0.156. PCR was last among the fitted feature models at RMSE 0.437. These results indicate that the ACS predictors contain some linear signal, but most tract-level Gi* variation is not explained by this feature set.

[[FIGURE:regression_metrics.png|Figure 3. Nested NTA-grouped out-of-fold RMSE for seven regression specifications. Forward-BIC OLS and Elastic Net are effectively tied, and every fitted feature model improves on the mean baseline.]]

The fold results put the small differences between models in context. Fold 1 was the hardest for every model, while Fold 3 was generally the easiest. The best feature-based model also changed slightly from fold to fold. The variation caused by changing the held-out NTAs was much larger than the RMSE difference between Forward-BIC OLS and Elastic Net.

[[FIGURE:regression_fold_rmse.png|Figure 4. Outer-fold RMSE values for each model. Circles show the five individual folds and diamonds show pooled out-of-fold RMSE.]]

[[TABLE:fold_rmse]]

The observed-versus-predicted plot shows where the overall metric hides a problem. Forward-BIC OLS follows the dense center of the Gi* distribution but pulls the largest positive z-scores toward the mean. Those extreme tracts are rare, so a squared-error model can have the best overall RMSE while still underpredicting the locations most relevant to hotspot analysis.

[[FIGURE:best_model_scatter.png|Figure 5. Out-of-fold Forward-BIC OLS predictions versus observed Gi* z-scores. The model underpredicts the most extreme positive values.]]

The residual map shows where those errors occurred. Positive residuals, shown in red, are tracts where the observed Gi* value was higher than the out-of-fold prediction. Negative residuals, shown in blue, are overpredictions. Large residuals are concentrated in a limited set of tracts rather than spread evenly across the city. This map is descriptive; I did not run a formal residual spatial-autocorrelation test.

[[FIGURE:best_model_residual_map.png|Figure 6. Out-of-fold residuals for Forward-BIC OLS, defined as observed Gi* minus predicted Gi*. Red indicates underprediction and blue indicates overprediction.]]

### 5.2 Collinearity diagnostics

[[TABLE:diagnostics]]

Log median household income had the highest VIF at 5.30. No vehicle available, renter occupancy, and bachelor’s degree or higher had VIF values between 3.74 and 4.29. The standardized condition number was 33.26. These values are consistent with moderate overlap among measures of income, education, housing, and urban form. They help explain why small OLS coefficients can change or disappear under regularization even when predictions remain similar.

### 5.3 Variable selection and coefficient shrinkage

The full-data Forward-BIC model selected two predictors: no vehicle available and poverty. No vehicle available was selected in all five outer folds. The second selected variable alternated between poverty and unemployment, and one fold also added log population. This pattern suggests that the no-vehicle association is more stable than the choice among several correlated socioeconomic measures.

[[FIGURE:forward_bic_selection_frequency.png|Figure 7. Frequency of Forward-BIC predictor selection across the five outer training samples. Only predictors selected at least once are shown.]]

[[TABLE:coefficient_comparison]]

No vehicle available had a standardized coefficient of 0.165 in Full OLS, 0.179 in Forward-BIC OLS, 0.143 in Ridge, 0.160 in Lasso, and 0.146 in Elastic Net. Poverty remained positive across these models. Renter occupancy was small in Full OLS, smaller under Lasso and Elastic Net, and excluded by Forward BIC. Log household income and bachelor’s degree or higher were already close to zero in Full OLS and were removed by the sparse models.

Lasso retained 6 of 13 coefficients in the full-data fit, while Elastic Net retained 4. Ridge kept all predictors. The path figure makes the different penalties visible. Ridge changes coefficients continuously and keeps them nonzero over the plotted range. Lasso drives weaker coefficients exactly to zero as α increases.

[[FIGURE:coefficient_paths.png|Figure 8. Ridge and Lasso coefficient paths on the standardized feature matrix. Ridge shrinks coefficients smoothly; Lasso produces exact zeros as regularization increases.]]

[[FIGURE:coefficient_heatmap.png|Figure 9. Standardized coefficients from the full-data descriptive fits. Forward BIC, Lasso, and Elastic Net are sparse, while Ridge and PCR distribute weight more broadly.]]

The no-vehicle coefficient should not be read as a behavioral or causal effect. It may stand in for dense urban form, transit access, renter concentration, commercial activity, or omitted neighborhood structure. The model only shows that the variable helps predict the Gi* outcome after conditioning on the other included ACS measures.

### 5.4 Hotspot classification

Only 14 of the 2,243 modeling tracts were labeled hotspots, a prevalence of 0.0062.

[[TABLE:classification]]

The logistic model achieved ROC-AUC 0.821, so its ranking was better than random. PR-AUC was 0.046, above the prevalence baseline but low in absolute terms. At a 0.5 threshold, it identified 10 of 14 hotspots, giving recall 0.714. It also classified 533 non-hotspots as positive, so precision was only 0.018 and F1 was 0.036. Balanced class weights improved attention to the rare class, but they did not produce a precise positive classification rule.

[[PAGEBREAK]]

## 6. Discussion

### 6.1 What the model comparison shows

The mean baseline makes the amount of predictive improvement easier to judge. All six feature-based regressions improved on it, but their R² values remained between 0.151 and 0.169. Forward BIC and Elastic Net reached almost the same error through different routes: one selected a very small OLS model, while the other combined shrinkage and sparsity. Their near tie is more informative than naming one winner from the third decimal place.

The diagnostics also connect the results to the model theory from class. Moderate collinearity did not make Full OLS unusable, but it made several small conditional coefficients unstable. Ridge reduced their magnitude without removing variables. Lasso and Elastic Net made the model sparse. Forward BIC chose a discrete two-variable specification. PCR addressed correlated predictors by rotating them, but the 12-component full fit and slightly worse test error show that predictor variance alone did not provide a better outcome representation.

### 6.2 Why prediction remains limited

The target describes arrest event locations, while the features describe tract residents. These concepts overlap only partly. Transit stations, retail districts, courthouses, jails, parks, nightlife, and daily population flows can affect arrest locations without appearing in residential ACS variables. Policing deployment and reporting practices are also absent. Gi* further includes neighboring counts, so tract geometry and spatial weights contribute to the outcome.

The models perform worst for the highest Gi* values. Grouping folds by NTA prevents adjacent or nearby tracts within the same NTA from being split casually across training and test sets. That makes the evaluation harder but more credible. It also shows that the current features do not carry enough information to reproduce rare spatial extremes.

### 6.3 Assumptions and threats to validity

The models assume linear relationships after the three log transformations. They do not include interactions or nonlinear thresholds. Spatial independence is unlikely, and NTA grouping does not remove dependence across NTA borders. The VIF and condition-number calculations describe predictor collinearity but do not address spatially correlated residuals.

The count-based target highlights where recorded events cluster, not resident risk. A population rate would answer a different question and could be unstable in low-population tracts. The z > 1.96 hotspot definition also does not apply a multiple-testing correction. With only 14 positives, classification metrics and coefficients are highly sensitive to a few tracts. The logistic result is less rigorously evaluated than the regression comparison because its C tuning is not nested.

### 6.4 Responsible use

This analysis should not be used to allocate enforcement or label communities as dangerous. Arrest data reflect both events and institutional decisions, and ACS variables describe aggregate populations rather than arrested individuals. The project is useful as a model-comparison exercise: it shows how grouping, nested tuning, regularization, variable selection, rare outcomes, and spatial target construction change what can be claimed from the same data.

## 7. Conclusion

ACS tract characteristics provide some predictive information about the spatial concentration of 2025 arrests, but the signal is limited. Forward-BIC OLS and Elastic Net produced nearly identical out-of-fold RMSE values of about 0.433, compared with 0.476 for the mean baseline. Forward BIC selected no vehicle available and poverty in the full-data descriptive fit. The no-vehicle coefficient was also the most stable positive coefficient across OLS and the regularized models.

The comparison does not support a large advantage for one algorithm. The best models explained about 17% of the out-of-fold variation, and all of them underpredicted extreme positive Gi* values. The logistic model ranked hotspots reasonably well but produced many false positives. A stronger next version would add land-use, transit, institutional, and daytime-population variables; test residual spatial autocorrelation; compare count and population-adjusted targets; and use nested calibration and threshold selection for the classifier.

## References

- [1] NYC Open Data. “NYPD Arrests Data (Historic).” https://data.cityofnewyork.us/widgets/8h9b-rp9u
- [2] NYC Open Data. “2020 Census Tracts.” https://data.cityofnewyork.us/City-Government/2020-Census-Tracts/63ge-mke6
- [3] U.S. Census Bureau. “2020–2024 ACS 5-Year Estimates: Data Release.” https://www.census.gov/programs-surveys/acs/news/data-releases/2024/release.html
- [4] U.S. Census Bureau. “American Community Survey Information Guide.” https://www.census.gov/programs-surveys/acs/about/information-guide.html
- [5] New York City Police Department. “NYPD Arrest Incident Level Data Footnotes.” https://data.cityofnewyork.us/api/views/8h9b-rp9u/files/1e24ad70-9ad6-449f-8bae-8e05f3d50533
- [6] Getis, A., and J. K. Ord. “The Analysis of Spatial Association by Use of Distance Statistics.” Geographical Analysis, 24(3), 1992, 189–206.
- [7] Tibshirani, R. “Regression Shrinkage and Selection via the Lasso.” Journal of the Royal Statistical Society: Series B, 58(1), 1996, 267–288.
- [8] Hoerl, A. E., and R. W. Kennard. “Ridge Regression: Biased Estimation for Nonorthogonal Problems.” Technometrics, 12(1), 1970, 55–67.
- [9] Zou, H., and T. Hastie. “Regularization and Variable Selection via the Elastic Net.” Journal of the Royal Statistical Society: Series B, 67(2), 2005, 301–320.
- [10] scikit-learn developers. “Linear Models.” https://scikit-learn.org/stable/modules/linear_model.html
- [11] Rey, S. J., and L. Anselin. “PySAL: A Python Library of Spatial Analytical Methods.” The Review of Regional Studies, 37(1), 2007, 5–27.
