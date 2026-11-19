# Explaining and Predicting Spatial Concentrations of Arrests in New York City

**A Comparison of Linear, Regularized, Dimension-Reduction, and Classification Models**

Sunny Yueh
CS655 Final Project — Simplified Core Analysis
November 2026

[[PAGEBREAK]]

## Abstract

This project studies whether census-tract socioeconomic and housing characteristics are associated with the spatial concentration of arrests in New York City. I combined 278,953 geocoded NYPD arrests from calendar year 2025 with 2020 census-tract boundaries and 13 predictors from the 2020–2024 American Community Survey (ACS) five-year estimates. Arrest points were assigned to census tracts, aggregated to counts, and converted to Local Getis–Ord Gi* z-scores. These z-scores measure whether a tract belongs to a local cluster of unusually high or low arrest counts. The main regression comparison includes ordinary least squares (OLS), Ridge, Lasso, Elastic Net, and principal-components regression (PCR). A regularized logistic regression provides a secondary classification analysis for tracts with Gi* greater than 1.96.

All preprocessing was placed inside scikit-learn pipelines, and performance was evaluated with five-fold cross-validation grouped by Neighborhood Tabulation Area (NTA). Lasso had the lowest cross-validated RMSE (0.432) and the highest R² (0.173), but its advantage over Elastic Net and Ridge was small. The strongest stable positive regression coefficient was the percentage of households with no vehicle available. Lasso retained six of thirteen predictors. The hotspot classifier achieved ROC-AUC 0.821 and PR-AUC 0.046, compared with a hotspot prevalence of only 0.006; however, precision at a 0.5 threshold was only 0.018. The results show useful predictive signal but also substantial unexplained spatial variation. They should be interpreted as tract-level associations, not causal effects and not measures of resident criminal behavior.

## 1. Introduction

Police arrest events are spatially uneven. Some locations contain transit hubs, commercial corridors, entertainment districts, public facilities, or concentrated police activity, while other locations are mainly residential. A simple tract arrest count describes where events were recorded, but it does not indicate whether a high count is part of a broader spatial cluster. This project therefore uses Local Getis–Ord Gi* to turn raw counts into a neighborhood-aware outcome.

The main research question is: **How well can socioeconomic and housing characteristics from the ACS explain and predict the spatial concentration of 2025 arrests across New York City census tracts?** A secondary question asks whether logistic regression can identify the small set of tracts classified as high-arrest hotspots.

The project contributes a reproducible pipeline that connects three types of analysis. First, spatial processing converts arrest points into tract-level counts and Gi* outcomes. Second, several models taught in class are compared under the same feature set and grouped validation design. Third, the fitted coefficients and prediction errors are interpreted in relation to each model’s objective and assumptions. The aim is not to choose a complicated algorithm at any cost. It is to understand what is learned—and what is lost—when moving from OLS to regularization, dimension reduction, and classification.

The word **arrest** is used throughout. The NYPD file records enforcement events rather than all criminal incidents. Counts can be affected by policing practices, geocoding rules, land use, daytime population, and reporting systems. Therefore, this analysis does not treat arrests as a direct measure of crime or of the behavior of tract residents.

[[PAGEBREAK]]

## 2. Preliminary Background

### 2.1 Spatial concentration with Local Getis–Ord Gi*

Let c_i denote the 2025 arrest count in tract i, and let w_ij be the spatial weight between tract i and tract j. Queen contiguity assigns a positive weight when two polygons share an edge or a vertex. The weights are row-standardized and the focal tract is included for Gi*. Conceptually, the local statistic compares the weighted sum around tract i with the sum expected under spatial randomness:

> Equation 1. Gi*_i = [Σ_j w_ij c_j − x̄ Σ_j w_ij] / [S times a weight-dependent standardization term].

A large positive z-score indicates that tract i is surrounded by high arrest counts relative to the citywide distribution. A value greater than 1.96 defines the binary hotspot label in this simplified analysis. Gi* is used as a target construction method, not as proof that the local pattern has a particular social cause.

### 2.2 Linear regression and prediction error

For each tract, let x_i contain the standardized ACS predictors and let y_i be the Gi* z-score. OLS estimates an intercept β_0 and coefficient vector β by minimizing residual sum of squares:

> Equation 2. β_hat_OLS = arg min_β Σ_i [y_i − (β_0 + x_i^T β)]².

OLS is useful as an interpretable baseline. Its conditional mean is linear in the predictors, and standard inferential results additionally rely on independent, constant-variance errors. Those assumptions are imperfect here: neighboring tracts can share unmeasured spatial conditions, and the Gi* target itself is spatially constructed. Correlated ACS predictors can also make individual OLS coefficients unstable even when predictions remain reasonable.

Performance is summarized with root mean squared error, mean absolute error, and R². RMSE penalizes large misses more strongly than MAE. R² compares model error with the error from predicting the target mean; a value near zero means that little variation is explained, while a negative value would indicate performance worse than the mean baseline.

### 2.3 Ridge, Lasso, and Elastic Net

Regularization changes the OLS objective by penalizing coefficient magnitude. Ridge uses an L2 penalty:

> Equation 3. arg min_β [RSS + α Σ_j β_j²].

Ridge shrinks correlated coefficients toward zero but normally keeps all predictors. Lasso uses an L1 penalty:

> Equation 4. arg min_β [RSS + α Σ_j |β_j|].

Because the L1 objective has corners, some Lasso coefficients become exactly zero. This creates a sparse model, although a zero coefficient is not evidence that a variable has no causal relevance. Elastic Net combines both penalties:

> Equation 5. arg min_β [RSS + α {ρ Σ_j |β_j| + (1−ρ)/2 Σ_j β_j²}].

The mixing value ρ controls the balance between Lasso-like sparsity and Ridge-like grouping of correlated features. All predictors must be standardized before comparing penalty magnitudes. The hyperparameter α controls the bias–variance tradeoff: stronger shrinkage increases bias but can reduce variance and improve prediction on new groups.

### 2.4 Principal-components regression

PCR first applies principal component analysis to the standardized feature matrix X. PCA finds orthogonal directions v_k that maximize predictor variance. The component scores Z = XV are then used in a linear regression. Keeping fewer than all components reduces dimension and eliminates exact collinearity.

PCR differs fundamentally from regularization because PCA does not use y when choosing directions. A component with low predictor variance may still be useful for predicting arrests, while a high-variance component may not be useful. PCR can stabilize a model but makes coefficients less directly interpretable because each component is a mixture of original ACS variables.

### 2.5 Logistic regression

For the secondary task, y_i is one if Gi*_i > 1.96 and zero otherwise. Logistic regression models the log-odds of a hotspot:

> Equation 6. log[p_i/(1−p_i)] = β_0 + x_i^T β.

The parameters minimize penalized Bernoulli log loss. Exponentiating a standardized coefficient gives the conditional odds ratio associated with a one-standard-deviation increase in that predictor. Because hotspots are very rare, ROC-AUC is not sufficient by itself; PR-AUC, precision, recall, and F1 are also reported. The classifier uses balanced class weights so that missing a hotspot receives more weight during training.

## 3. Data

### 3.1 Sources and analytic unit

The arrest data come from the NYC Open Data **NYPD Arrests Data (Historic)** file [1]. The local snapshot contains 6,264,978 records. Only records dated from January 1 through December 31, 2025 were retained. The tract polygons are the NYC 2020 Census Tracts dataset [2]. Socioeconomic predictors come from the Census Bureau’s 2020–2024 ACS five-year estimates [3]. The Census Bureau describes five-year products as 60 months of collected survey data that support small geographies such as census tracts [4].

The analytic unit is one 2020 census tract identified by an 11-character GEOID. Target construction retained all 2,325 NYC tracts so that zero-arrest tracts were not silently removed. Supervised modeling excluded 82 zero-population tracts, leaving 2,243 observations.

[[TABLE:data_audit]]

### 3.2 Variables

The primary outcome is the continuous count-based Gi* z-score. The secondary outcome is a binary indicator equal to one when the z-score exceeds 1.96. Thirteen ACS predictors were used: total population, median age, median household income, unemployment rate, poverty rate, bachelor’s degree or higher, foreign-born percentage, public-transit commuting, housing vacancy, renter occupancy, no vehicle available, median gross rent, and the Gini index.

Three skewed predictors were transformed with log(1+x): total population, median household income, and median gross rent. Remaining values stayed on their documented scales. Missing feature values were median-imputed inside each model pipeline, and all features were standardized before fitting.

### 3.3 Spatial processing and quality checks

The historic arrest file was read in chunks to avoid loading more than six million rows at once. Dates were parsed, 2025 records were selected, and invalid coordinates were removed. Arrest coordinates were converted to points in EPSG:4326 and spatially joined to tract polygons using the `within` predicate. Of 278,953 valid 2025 points, 278,930 were assigned to a tract and 23 were unmatched, for a 99.992% assignment rate. The assigned counts sum back to the matched-point total.

ACS GEOIDs were loaded as text and validated as unique. All 2,325 tract GEOIDs matched one ACS row. Zero-population tracts were retained during spatial target construction but excluded before supervised modeling because residential ACS measures are structurally less meaningful in those locations.

[[FIGURE:arrest_count_map.png|Figure 1. Log-transformed 2025 arrest counts by census tract. The map shows strong spatial heterogeneity and motivates a neighborhood-aware target.]]

### 3.4 Data limitations

An arrest location is not necessarily an exact incident address. NYPD documentation notes that some records may be geocoded to a street segment, station house, transit stop, or boundary location [5]. ACS estimates also contain sampling error and represent a five-year period rather than a single 2025 measurement. Residential population does not represent daytime population, tourists, commuters, or venue activity. Finally, the predictors and target are both tract-level aggregates. Relationships at this level cannot be transferred to individuals; doing so would be an ecological fallacy.

[[PAGEBREAK]]

## 4. Methodology

### 4.1 Modeling design

Five regression models were fit to the same 13-feature matrix: OLS, Ridge, Lasso, Elastic Net, and PCR. This provides three meaningful families required by the project scope: classical linear modeling, penalized linear modeling, and dimension reduction followed by regression. Logistic regression is a sixth supervised approach used for the binary hotspot task.

The workflow used five-fold cross-validation grouped by NTA. All tracts in the same NTA were placed in the same fold. This is more conservative than a random tract split because nearby tracts often share spatial context. Imputation, standardization, PCA, and model fitting were performed through pipelines so that preprocessing was estimated only from the training part of each fold.

Hyperparameters were selected from small, interpretable grids. Ridge tested α in {0.1, 1, 10, 100}; Lasso tested α in {0.001, 0.01, 0.05, 0.1}; Elastic Net combined that α grid with ρ in {0.25, 0.5, 0.75}; PCR tested 4, 6, 8, 10, and 12 components; and logistic regression tested C in {0.01, 0.1, 1, 10}. The selected values were Ridge α=100, Lasso α=0.01, Elastic Net α=0.05 with ρ=0.25, PCR with 10 components, and logistic C=0.01.

This first implementation uses one grouped cross-validation layer for both model selection and out-of-fold prediction. It is intentionally simpler than nested cross-validation. Consequently, performance estimates may be mildly optimistic because each winning hyperparameter was chosen using the same fold structure later used for prediction. A final extended version should place hyperparameter search inside an outer grouped loop.

### 4.2 Training and optimization

OLS and Ridge solve convex least-squares problems. Lasso and Elastic Net are fit by coordinate descent, which repeatedly optimizes one coefficient while holding the others fixed. PCR uses singular-value-based PCA followed by OLS on retained component scores. Logistic regression uses the liblinear solver to minimize regularized log loss. Each method is deterministic under the fixed project seed.

### 4.3 Interpretation plan

Standardized coefficients are compared across regression models. A coefficient is the expected change in Gi* z-score for a one-standard-deviation predictor increase, holding other modeled predictors constant. For PCR, component coefficients were back-projected into the standardized original-feature space for a broad comparison, although the component representation remains the model actually fit.

Coefficient signs and sizes are interpreted as conditional associations. They do not establish a causal relationship between tract characteristics and policing outcomes. Special attention is given to whether regularization changes coefficient magnitude, whether Lasso produces sparsity, and whether predictive differences are large enough to matter.

[[FIGURE:gi_zscore_map.png|Figure 2. Local Getis–Ord Gi* z-scores based on 2025 arrest counts and Queen-contiguity neighbors. Red tracts belong to higher-count spatial concentrations.]]

[[PAGEBREAK]]

## 5. Experiments and Results

### 5.1 Regression comparison

[[TABLE:regression]]

Lasso produced the lowest grouped cross-validated RMSE at 0.432 and the highest R² at 0.173. Elastic Net was nearly identical. Ridge, PCR, and OLS had RMSE values around 0.435–0.436 and R² values around 0.156–0.159. The difference between Lasso and OLS RMSE was approximately 0.0043, or about one percent of OLS RMSE. Therefore, the result supports a small regularization benefit but not a dramatic victory.

The modest R² values are substantively important. ACS variables explain some cross-tract variation, but most Gi* variation remains unexplained. Arrest concentration depends on factors not represented in this feature set, including commercial land use, transit activity, institutional locations, policing deployment, and the spatial construction of the outcome.

[[FIGURE:regression_metrics.png|Figure 3. Grouped five-fold cross-validation RMSE for the five regression models. Differences are small, with Lasso and Elastic Net slightly better.]]

The observed-versus-predicted plot shows a second limitation. Lasso predicts the dense central part of the Gi* distribution but strongly shrinks the most extreme positive z-scores toward the mean. This is common under squared-error fitting when rare extremes have few comparable training examples. A model can achieve reasonable overall RMSE while still underpredicting the locations most relevant to hotspot analysis.

[[FIGURE:best_model_scatter.png|Figure 4. Cross-validated Lasso predictions versus observed Gi* z-scores. Extreme hotspots are systematically underpredicted.]]

### 5.2 Coefficient behavior

The largest stable positive regression coefficient was `no_vehicle_available_pct`. In OLS its standardized coefficient was 0.165, compared with 0.143 in Ridge and 0.160 in Lasso. Poverty, unemployment, renter occupancy, and log population also had positive retained Lasso coefficients. Lasso set seven of the thirteen standardized coefficients to zero and retained six.

These patterns are consistent with the theory of regularization. Ridge kept all predictors but reduced coefficient magnitudes, especially among correlated variables. Lasso and Elastic Net removed weaker conditional signals. PCR distributed effects across component directions and therefore produced a less sparse back-projected pattern. The coefficient heatmap also shows that the strongest result is more stable than the smaller coefficients.

[[FIGURE:coefficient_heatmap.png|Figure 5. Standardized coefficients across the regression models. Ridge shrinks all coefficients; Lasso and Elastic Net produce sparse solutions.]]

The no-vehicle result should not be interpreted as a behavioral or causal effect. The variable may partly capture dense urban form, transit accessibility, renter concentration, or commercial activity. Its coefficient is conditional on the other included ACS measures and may also absorb omitted neighborhood structure.

### 5.3 Hotspot classification

Only 14 of 2,243 modeling tracts were labeled hotspots, a prevalence of 0.0062. This severe imbalance makes classification difficult.

[[TABLE:classification]]

The logistic model achieved ROC-AUC 0.821, indicating useful ranking ability. PR-AUC was 0.046, which is much larger than the prevalence baseline of 0.006 but still low in absolute terms. At the fixed probability threshold of 0.5, the model identified 10 of 14 hotspots, giving recall 0.714. It also labeled 533 non-hotspots as positive, so precision was only 0.018 and F1 was 0.036. Balanced class weights helped recall but did not make the predicted positive class operationally precise.

The largest positive standardized log-odds coefficients were renter occupancy (0.573), no vehicle available (0.547), poverty (0.508), bachelor’s degree or higher (0.426), and foreign-born percentage (0.399). Because the event class is extremely small and predictors are correlated, individual rankings are unstable and should be treated as exploratory. Probability calibration and threshold selection would be necessary before any operational use.

[[PAGEBREAK]]

## 6. Discussion

### 6.1 What was learned from model comparison

The most important model-comparison result is not simply that Lasso ranked first. Lasso and Elastic Net performed almost identically, while Ridge, PCR, and OLS were close behind. This pattern suggests that the 13 ACS variables contain a limited but real linear signal and that mild shrinkage improves generalization across NTAs. It does not suggest that one algorithm discovered a fundamentally different prediction rule.

Lasso is attractive for this application because it combines the best observed RMSE with a six-variable representation. That sparsity creates a clearer summary for discussion. Ridge may still be preferable if the goal is stable prediction when correlated ACS features should remain together. OLS remains valuable because its coefficients are the most direct baseline and the performance cost was small. PCR reduced collinearity but did not improve prediction, consistent with the fact that PCA selects directions using predictor variance rather than outcome relevance.

### 6.2 Why performance is limited

The model uses residential socioeconomic features to explain a target based on arrest event locations. Those two concepts overlap only partially. A tract with a major transit station, retail district, courthouse, jail, park, nightlife zone, or large daytime population may have high arrest concentration that cannot be explained by residential ACS characteristics. The Gi* outcome also incorporates neighboring counts, so local geometry and spatial weights affect the target.

The strongest underprediction occurs for high positive Gi* values. Squared-error models are pulled toward the majority of ordinary tracts, and grouped cross-validation prevents nearby tracts from automatically carrying the same local signal into the test fold. This makes the evaluation more realistic but also exposes how little information the ACS feature matrix contains about rare extreme locations.

### 6.3 Assumptions and threats to validity

The main models assume a linear or log-linear relationship after transformations. They do not include interactions or nonlinear thresholds. Residual independence is unlikely because spatially adjacent areas share omitted variables. Grouping by NTA reduces direct leakage but does not eliminate all spatial dependence across NTA boundaries.

The outcome is count-based rather than adjusted for population. Count hotspots may highlight activity centers and institutional tracts rather than resident exposure. Conversely, population-adjusted rates can become unstable in low-population tracts and still fail to represent daytime population. The present analysis therefore answers a specific question about spatial concentration of recorded arrest counts.

The hotspot definition uses the analytic threshold z > 1.96 without a multiple-testing correction. With only 14 positive tracts, probability metrics and coefficients have high sampling uncertainty. In addition, the current single-layer grouped cross-validation uses the same fold system for model selection and prediction. A nested design is needed for a final unbiased comparison.

### 6.4 Responsible interpretation

These models should not be used to allocate enforcement or to label communities as dangerous. Arrest data are generated by both underlying events and institutional processes. The ACS variables describe aggregate tract populations, not individuals involved in an arrest. The useful output of this project is methodological: it shows how spatial outcomes, regularization, grouped validation, rare-event classification, and model interpretation interact.

## 7. Conclusion

This project asked whether tract-level ACS characteristics can explain and predict spatial concentrations of 2025 arrests in New York City. The answer is **partly, but with important limits**. Five linear-model approaches produced positive out-of-sample R² values, and Lasso had the best score with RMSE 0.432 and R² 0.173. Its advantage over Elastic Net was negligible and its advantage over OLS was small. Regularization improved parsimony: Lasso retained six predictors, led by the percentage of households with no vehicle available.

Logistic regression ranked rare hotspots reasonably well, with ROC-AUC 0.821, but very low precision showed that ranking ability does not translate automatically into useful positive classifications. The models performed worst for the most extreme hotspots, indicating that residential ACS features omit important aspects of land use, activity, institutions, and policing.

The next version should add nested grouped cross-validation, a mean-only baseline, forward-BIC selection, population-rate and K-nearest-neighbor sensitivity analyses, residual Moran’s I, calibration, and exploratory K-Means/GMM profiles. Those extensions would strengthen the project without changing its central conclusion: socioeconomic data provide a meaningful but incomplete description of where arrest concentrations occur.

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
