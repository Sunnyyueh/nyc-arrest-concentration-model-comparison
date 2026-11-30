# Predicting Spatial Concentrations of 2025 Arrests in New York City

**A Comparison of Regression Models Using Census Tract Characteristics**

Sunny Yueh
CS655 Final Project
November 2026

[[PAGEBREAK]]

## Abstract

This project asks whether neighborhood characteristics from the American Community Survey (ACS) can help predict where 2025 arrests are spatially concentrated in New York City. The unit of analysis is the census tract. I loaded 278,953 arrest records with valid coordinates, assigned 278,930 of them to 2020 census tract boundaries, and used 13 ACS variables describing population, income, housing, and commuting. Instead of predicting the arrest count directly, I used the Local Getis-Ord Gi* z-score as the main outcome. This score identifies tracts that are part of a local concentration of high arrest counts.

The main goal is model comparison. I evaluated a mean baseline, full ordinary least squares (OLS), Forward-BIC OLS, Ridge, Lasso, Elastic Net, and principal components regression (PCR). I used five outer folds grouped by Neighborhood Tabulation Area (NTA), with three inner grouped folds for tuning the regularized models and PCR. This setup keeps the test fold separate from model selection and gives every tract one out-of-fold prediction.

Forward-BIC had the lowest pooled RMSE at 0.43264, but Elastic Net was almost identical at 0.43281. The difference, 0.00017, was far smaller than the fold-to-fold RMSE variation of about 0.05, so I treat the models as practically tied. Both improved on the mean baseline RMSE of about 0.476 by roughly 9 percent. The best out-of-fold R² was 0.169, which means that most of the variation remained unexplained. No vehicle available was the most stable Forward-BIC predictor, appearing in all five outer training samples, but I interpret it as a tract-level association and possible proxy rather than a cause. A secondary hotspot classifier found 10 of 14 hotspot tracts but also produced 533 false positives. Overall, the ACS variables add a modest amount of predictive information, but they are not sufficient for accurate hotspot classification or causal interpretation.

## 1. Introduction

Arrests are not evenly distributed across New York City. Some places contain transit stations, commercial corridors, courts, entertainment areas, or other locations that bring together many people and police activity. A tract with a high arrest count may also be surrounded by tracts with high counts. For this reason, I focus on local spatial concentration rather than treating each tract count as an isolated number.

The main research question is straightforward: **How well can ACS neighborhood characteristics predict the spatial concentration of 2025 arrests across New York City census tracts?** A second, exploratory question asks whether a logistic regression model can identify the small number of tracts with unusually high Gi* scores.

This is a useful model-comparison problem because the predictors overlap. Poverty, income, renting, transit use, education, and vehicle availability all describe related parts of neighborhood structure. Full OLS gives an easy coefficient reference, but correlated predictors can make individual coefficients unstable. Forward BIC and Lasso select smaller sets of variables. Ridge keeps all predictors but shrinks their coefficients. Elastic Net combines shrinkage and variable selection. PCR takes a different route by replacing the original predictors with principal components. Comparing these approaches shows whether a more flexible penalty or a reduced set of variables meaningfully improves prediction.

The project also provides a reason to separate numerical ranking from practical importance. A model can have the lowest RMSE without being meaningfully better than another model. In this project, the two best RMSE values differ only in the fourth decimal place, while performance changes much more across geographic folds. I therefore focus on what the models teach us, not only on which row appears first in a table.

The word *arrest* needs to be interpreted carefully. The NYPD data record enforcement events, not every crime that occurred. Arrest locations may reflect police activity, land use, transit, reporting practices, and geocoding rules. The ACS variables describe tract populations, while an arrested person may not live in the tract where the event was recorded. The analysis therefore concerns tract-level prediction. It does not measure individual behavior or prove why arrests occur.

## 2. Background

### 2.1 The outcome: Local Getis-Ord Gi*

The target variable is the Local Getis-Ord Gi* z-score calculated from 2025 arrest counts. Let c_i be the arrest count for tract i and w_ij represent whether tract j is a spatial neighbor of tract i. I used Queen contiguity, meaning that two polygons are neighbors when they share either an edge or a corner. The Gi* statistic compares the weighted local count around tract i with the citywide distribution:

> Equation 1. Gi*_i = [Σ_j w_ij c_j − x̄ Σ_j w_ij] / [S times a weight-dependent standardization term].

A large positive Gi* value means that a tract belongs to a local concentration of high arrest counts. A value near zero means the local pattern is not very different from the citywide expectation. A negative value indicates a local concentration of lower counts. The Gi* score is continuous, so regression is the main modeling task. For the secondary classification analysis, I label a tract as a hotspot when Gi* is greater than 1.96.

[[FIGURE:gi_zscore_map.png|Figure 1. Local Getis-Ord Gi* z-scores based on 2025 arrest counts. Red tracts are part of stronger local concentrations of high counts.]]

### 2.2 Mean baseline and OLS

The mean baseline is the simplest model in the comparison. For each outer fold, it calculates the mean Gi* value using only the training data. It then gives that same prediction to every tract in the held-out fold. The baseline does not use any ACS predictors, and it is not included as a feature in the other models. Its purpose is to answer a basic question: do the ACS variables improve prediction compared with always guessing the training-set mean?

OLS predicts the outcome as a linear combination of the 13 predictors. It estimates coefficients by minimizing the residual sum of squares:

> Equation 2. β_hat_OLS = arg min_β Σ_i [y_i − (β_0 + x_i^T β)]².

OLS is useful because its coefficients are direct and easy to compare. A positive standardized coefficient means that a higher predictor value is associated with a higher predicted Gi* score after holding the other included predictors constant. However, that interpretation depends on the model specification and does not establish causation. Spatial dependence also makes the usual independent-error assumption unrealistic.

### 2.3 Forward selection and regularization

Forward-BIC begins with an intercept-only model. At each step, it tries the remaining variables and adds the one that lowers the Bayesian Information Criterion the most. BIC rewards fit but penalizes model size. The procedure stops when no unused variable improves BIC. This creates a small model that may be easier to explain than full OLS.

> Equation 3. BIC = n ln(RSS/n) + k ln(n).

Here, n is the number of training observations and k is the number of estimated coefficients. A variable is useful only if its reduction in residual error is large enough to offset the extra complexity penalty. Forward-BIC is a discrete search procedure, not a shrinkage method: after the variables are selected, their coefficients are estimated with ordinary OLS.

Ridge, Lasso, and Elastic Net handle overlapping predictors by adding penalties. Ridge uses the squared size of the coefficients:

> Equation 4. arg min_β [RSS + α Σ_j β_j²].

Ridge usually keeps all predictors but pulls their coefficients toward zero. This can reduce instability when predictors carry similar information. Lasso uses the absolute size of the coefficients:

> Equation 5. arg min_β [RSS + α Σ_j |β_j|].

Because of the L1 penalty, Lasso can set weaker coefficients exactly to zero. Elastic Net combines the two penalties:

> Equation 6. arg min_β [RSS + α {ρ Σ_j |β_j| + (1−ρ)/2 Σ_j β_j²}].

The parameter α controls the overall penalty, and ρ controls the balance between Lasso and Ridge behavior. The predictors were standardized before these models were fitted, so the penalties act on a comparable scale. A coefficient of zero means that the variable was not needed by that fitted prediction rule. It does not mean that the variable has no real-world importance.

### 2.4 PCR and logistic regression

PCR first applies principal component analysis to the standardized predictors. The components are uncorrelated combinations of the original variables. OLS is then fitted to a selected number of components. This approach removes direct collinearity, but the components are chosen to explain variation in the predictors, not necessarily variation in Gi*. PCR is therefore useful as a comparison, but it is not guaranteed to predict the outcome better.

> Equation 7. Z_K = X W_K, followed by y = β_0 + Z_K γ + ε.

The columns of W_K are the first K principal-component directions, and Z_K contains the resulting component scores. The tuning step chooses K. Using fewer components reduces dimension, but it can also discard directions that are useful for predicting Gi*.

Logistic regression is used only for the secondary hotspot task. It predicts the probability that a tract has Gi* greater than 1.96. Because only 14 hotspot tracts are present, overall accuracy would be misleading. A model could predict every tract as non-hotspot and still appear highly accurate. I therefore focus on precision, recall, F1, ROC-AUC, and PR-AUC.

> Equation 8. log[p_i / (1−p_i)] = β_0 + x_i^T β.

The logistic model converts a linear score into a probability between zero and one. I used balanced class weights so that the 14 positive cases receive more influence during fitting. This changes the loss weights; it does not create additional hotspot examples.

[[TABLE:model_roles]]

## 3. Data

### 3.1 Sources and unit of analysis

The arrest records come from the NYC Open Data NYPD Arrests Data (Historic) file [1]. I retained records dated from January 1 through December 31, 2025 with valid coordinates. Census tract polygons come from NYC's 2020 Census Tracts dataset [2]. The predictors come from the U.S. Census Bureau's 2020-2024 ACS five-year estimates [3]. These ACS values summarize five years of survey responses; they do not mean that the arrest outcome covers five years.

One row in the modeling data represents one census tract, not one arrest and not one person. I used all 2,325 tracts while calculating the spatial outcome, then removed 82 tracts with zero ACS population from supervised modeling. The final regression dataset contains 2,243 observations and 13 predictors. This is a reasonable size for the relatively simple models used here. In each outer fold, approximately 1,794 tracts are available for training. Still, the tracts are not fully independent because nearby areas can share similar conditions.

[[TABLE:data_audit]]

### 3.2 Predictors and preprocessing

The predictors are total population, median age, median household income, unemployment, poverty, bachelor's degree or higher, foreign-born percentage, public-transit commuting, housing vacancy, renter occupancy, no vehicle available, median gross rent, and the Gini index. I applied log(1+x) transformations to total population, median household income, and median gross rent because these variables were strongly right-skewed.

Missing values were replaced with the training-set median. The regularized models and PCR also standardized the predictors using parameters calculated from the training data. Imputation, scaling, and PCA were placed inside each training pipeline. This prevents information from the held-out fold from influencing preprocessing.

### 3.3 Data limitations

The data describe two different things. The ACS predictors mainly describe residents and households, while the arrest outcome describes recorded event locations. A tract may have a train station, business district, courthouse, park, nightlife area, or large daytime population that is not captured by residential ACS variables. Arrest coordinates can also be assigned to a nearby street segment, transit stop, station house, or boundary location [4]. These differences limit the prediction problem before any model is fitted.

The analysis is also ecological. A relationship between two tract-level variables cannot be applied directly to individuals. For example, a tract with a high percentage of households without a vehicle may also have higher density, better transit, more renting, or more commercial activity. The data do not identify whether an arrested person owns a vehicle or lives in that tract.

[[PAGEBREAK]]

## 4. Methodology

### 4.1 Why the folds are grouped by NTA

I used five outer folds based on NTA rather than randomly assigning individual tracts. The 2,243 modeling tracts belong to 214 NTA groups. `GroupKFold` keeps every tract from the same NTA in the same fold. Each fold contains about 42 or 43 complete NTAs and about 448 or 449 tracts. The folds are not five boroughs or five continuous regions; each contains NTAs from across the city. `GroupKFold` is deterministic and does not shuffle the tracts.

The reason for grouping is spatial leakage. Nearby tracts can resemble one another, and the Gi* outcome already includes neighboring counts. If tracts from the same neighborhood were split randomly between training and test data, the test set could be too similar to the training set. NTA grouping does not remove every spatial relationship across NTA borders, but it creates a more demanding and more believable evaluation.

For each of the five rounds, I trained the model on four outer folds and predicted the fifth. Every tract therefore receives one out-of-fold prediction from a model that did not train on that tract. I pooled these predictions before calculating the final RMSE, MAE, and R².

### 4.2 Model training and configuration

These models do not have neural-network layers. In this project, model architecture means the predictors or components that enter a linear prediction rule and whether the fitting objective includes a penalty. Every model was evaluated on the same untouched outer test fold, so the comparison is based on the same observations rather than different train-test splits.

[[TABLE:model_training]]

Ridge, Lasso, Elastic Net, and PCR require choices such as penalty strength or number of components. I selected these settings with three additional grouped folds inside each outer training set. The outer test fold was not used to choose them. Ridge tested α values of 0.1, 1, 10, and 100. Lasso tested 0.001, 0.01, 0.05, and 0.1. Elastic Net used the same α values with ρ values of 0.25, 0.50, and 0.75. PCR tested 4, 6, 8, 10, and 12 components.

For each candidate setting, the grid search calculated mean inner-fold RMSE. The setting with the lowest mean inner-fold RMSE was refitted on the complete outer training sample and then used once to predict the untouched outer test fold. This is the nested part of the design: model choice happens inside, while performance measurement happens outside.

Forward-BIC selection was also repeated separately inside each outer training sample. This point is important. Selecting variables once on the complete dataset and then cross-validating would allow the held-out tracts to influence the selected model. Full-data fits were produced only after evaluation to describe coefficients and selected variables.

### 4.3 Evaluation metrics

RMSE is the primary regression metric. It gives extra weight to large mistakes, which matters because a few tracts have very high Gi* scores. MAE gives the average absolute error and is less affected by the most extreme tracts. R² describes how much out-of-fold variation is explained relative to a mean prediction. An R² of 0.169 does not mean 16.9 percent accuracy. It means that the model explains about 16.9 percent of the variation in the held-out outcomes.

I also report the standard deviation of RMSE across the five outer folds. This shows how much performance changes when different NTA groups are held out. A small difference in pooled RMSE should not be treated as meaningful when the fold-to-fold variation is much larger.

For the hotspot classifier, recall measures the share of the 14 hotspot tracts that were found. Precision measures how many predicted hotspots were actually hotspots. PR-AUC is especially useful because the positive class is extremely rare. ROC-AUC is reported, but it can look encouraging even when the positive predictions have low precision.

### 4.4 Assumptions and reproducibility

All regression models assume that the transformed predictors combine approximately linearly to predict Gi*. OLS also relies on stable coefficients and independent errors for its usual statistical inference, but nearby tracts can remain related across NTA boundaries. I therefore use the models mainly for out-of-sample prediction and comparison, not for causal claims or conventional coefficient significance tests. Ridge, Lasso, and Elastic Net change the coefficient estimates through penalties, while PCR changes the predictor representation; none of these methods automatically solves omitted-variable bias or spatial dependence.

The analysis is organized as a script-based pipeline rather than a single notebook. Separate modules handle data loading, feature construction, the spatial Gi* outcome, model training, evaluation, and visualization. A configuration file records the analysis year, random seed, and input paths. The accompanying README gives the Python environment, installation command, analysis command, and validation commands. This structure is intended to let the GitHub codebase reproduce the tables and figures used in the report.

## 5. Experiments and Results

### 5.1 Overall regression results

[[TABLE:regression]]

All six feature-based regression models improved on the mean baseline. The baseline RMSE was about 0.476. It was generated separately in each outer fold by predicting the training-set mean for every held-out tract. Forward-BIC had the lowest pooled RMSE at 0.43264, followed by Elastic Net at 0.43281. Both reduced RMSE by about 9 percent compared with the baseline.

The improvement is real but modest. The best R² was 0.169, and the remaining feature-based models ranged from 0.151 to 0.168. The models therefore capture some tract-level signal, but they leave most of the Gi* variation unexplained. PCR was the weakest feature-based model, although it still outperformed the mean baseline. This result suggests that directions with high variation in the ACS predictors were not automatically the directions most useful for predicting arrest concentration.

[[FIGURE:regression_metrics.png|Figure 2. Pooled out-of-fold RMSE for the seven regression specifications. Lower values indicate smaller prediction error.]]

### 5.2 Why the top two models are a practical tie

Forward-BIC ranks first numerically, but the gap from Elastic Net is only 0.00017. The standard deviation of RMSE across geographic folds is approximately 0.052 for Forward-BIC and 0.051 for Elastic Net, or about 0.05 for both. The change caused by holding out a different group of NTAs is therefore roughly 300 times larger than the gap between the two pooled RMSE values.

For this reason, I describe Forward-BIC and Elastic Net as practically tied. Forward-BIC may still be preferred when interpretation is the priority because it uses only a small set of predictors. That is a reason based on simplicity, not evidence that it is clearly more accurate. The fold results also show that the hardest geographic fold was difficult for every model, so the remaining error cannot be solved simply by changing from one linear model to another.

[[FIGURE:regression_fold_rmse.png|Figure 3. RMSE across the five NTA-grouped outer folds. Circles show individual folds and diamonds show pooled out-of-fold RMSE.]]

### 5.3 Variable selection and coefficients

The full-data Forward-BIC fit selected no vehicle available and poverty. Across the five outer training samples, no vehicle available was selected five times, poverty three times, unemployment twice, and log population once. This pattern suggests that no vehicle available is the most stable predictor, while the second variable can change when the geographic training sample changes.

[[FIGURE:forward_bic_selection_frequency.png|Figure 4. Frequency of Forward-BIC predictor selection across the five outer training samples.]]

[[TABLE:coefficient_comparison]]

The standardized no-vehicle coefficient was positive in Full OLS, Forward-BIC, Ridge, Lasso, and Elastic Net. Ridge kept all 13 coefficients but reduced their magnitudes. Lasso retained 6 nonzero coefficients in the descriptive full-data fit, and Elastic Net retained 4. The different models therefore reached similar prediction error with different coefficient patterns.

This stability should not be confused with a causal result. The analysis does not show that lacking a vehicle causes arrests. No vehicle available can act as a proxy for density, transit access, renter concentration, central-city location, commercial activity, or land use that was not included in the model. In addition, the arrest data describe where an event was recorded, not the home or vehicle ownership of the arrested person. The appropriate conclusion is that the variable is useful for tract-level prediction within this dataset.

### 5.4 Where the regression models fail

The observed-versus-predicted plot shows a clear limitation. Predictions stay near the middle of the Gi* distribution, while the largest observed values are underpredicted. This is partly regression toward the mean: extreme positive tracts are rare, so the fitted model reduces overall error by producing less extreme predictions. It also suggests that the ACS variables are missing information that matters for the largest hotspots.

The residual map shows where the errors occur. Positive residuals indicate tracts where the observed Gi* score is higher than the out-of-fold prediction. Negative residuals indicate overprediction. The map is useful for seeing geographic patterns in error, but I use it descriptively. I did not run a formal Moran's I or another residual spatial-autocorrelation test, so I do not claim that the residual pattern is statistically significant.

[[FIGURE_PAIR:best_model_scatter.png|Figure 5a. Observed versus out-of-fold predicted Gi* values. Extreme positive outcomes are underpredicted.||best_model_residual_map.png|Figure 5b. Forward-BIC residuals. Red indicates underprediction.]]

### 5.5 Secondary hotspot classification

There were only 14 hotspot tracts among the 2,243 modeling observations. This is the main difficulty for classification. Although 2,243 observations are enough for comparing simple regressions with 13 predictors, the classifier has very few positive examples to learn from.

[[TABLE:classification]]

At a probability threshold of 0.5, logistic regression found 10 of the 14 hotspots, giving recall of 0.714. However, it also labeled 533 non-hotspots as hotspots. Precision was therefore only 0.018, and F1 was 0.036. ROC-AUC was 0.821, which indicates useful ranking, but PR-AUC was only 0.046. The classifier may help rank tracts for further study, but it is not a reliable yes-or-no hotspot rule.

The main regression comparison uses nested validation, but this secondary classifier was not wrapped in a separate outer tuning loop. Its value of C was selected with the same grouped stratified folds used to produce the cross-validated probabilities. The classification results are therefore exploratory and may be slightly optimistic. I keep them as a secondary analysis rather than using them to choose the main model or make an operational claim.

## 6. Discussion

### 6.1 What the model comparison teaches

The most useful result is not that Forward-BIC appears first in the table. It is that several models produce nearly the same prediction error even though they handle coefficients differently. Full OLS keeps every predictor. Ridge shrinks all of them. Lasso and Elastic Net create sparse models. Forward-BIC selects a very small OLS specification. PCR rotates the predictors into components. The narrow RMSE range among the feature-based models shows that the main limitation is the available information, not a failure to choose the correct linear algorithm.

Forward-BIC and Elastic Net illustrate this point especially well. Forward-BIC reaches the best numerical RMSE with a small, interpretable set of predictors. Elastic Net reaches almost the same result by combining L1 and L2 penalties. When two approaches with different coefficient structures have an RMSE gap of only 0.00017, selecting one as a clear predictive winner would overstate the evidence. A simpler model can be preferred for communication, but not because the measured accuracy difference is large.

The mean baseline is also important. It gives the comparison a lower reference point. All feature-based models beat the baseline, so the ACS variables do add information. At the same time, the best R² of 0.169 and the underprediction of extreme tracts show that this information is limited. Both parts of that conclusion matter.

### 6.2 Why prediction remains limited

The target and predictors describe related but different processes. Gi* is based on where arrests were recorded and on the counts in neighboring tracts. The ACS describes residential population characteristics. Residential measures cannot fully represent train stations, retail centers, courts, jails, parks, bars, tourist activity, commuters, events, or police deployment. These omitted conditions are plausible reasons that the models do worst for the most extreme Gi* values.

The use of one year of arrest data is another limitation. The analysis shows a 2025 pattern, but it does not show whether the same associations remain stable across years. Adding earlier years would allow a stronger test in which a model is trained on one period and evaluated on a later period. It would also help separate persistent geographic structure from unusual conditions in a single year.

### 6.3 Assumptions and interpretation

The regression models assume linear relationships after the three log transformations. They do not include interactions or nonlinear thresholds. The folds reduce leakage within NTAs, but tracts in neighboring NTAs can still be spatially related. For that reason, 2,243 rows should not be treated as 2,243 fully independent observations. The sample is reasonable for fitting the models used here, but spatial dependence and geographic variation reduce how confidently the results can be generalized beyond this setting.

The coefficient results are conditional associations. A positive coefficient means that the variable contributes to prediction after accounting for the other included variables and the fitted penalty. It does not prove that changing that variable would change arrests. This distinction is especially important for no vehicle available. The percentage may summarize a broader urban context rather than a direct mechanism.

The hotspot result has an additional problem: class imbalance. Fourteen positives are too few for a stable operational classifier. Balanced class weights make the model pay more attention to those cases, but they do not create new information. The high number of false positives is evidence that the current feature set and label definition do not support a precise classification rule.

### 6.4 Responsible use and next steps

This project should not be used to label neighborhoods as dangerous or to make enforcement decisions. Arrest data reflect recorded events and institutional choices, and the predictors describe aggregate tract populations. The analysis is best understood as a comparison of modeling approaches and a test of how much residential ACS data can explain.

A stronger next version would add land-use measures, subway and transit-hub locations, commercial activity, daytime population, institutional locations, and policing context. I would also test several years of arrest data, formally evaluate residual spatial autocorrelation, compare count-based and population-adjusted targets, and use nested threshold selection for the rare-event classifier.

## 7. Conclusion

The ACS variables provide a modest but measurable predictive signal for the spatial concentration of 2025 arrests. The best pooled out-of-fold RMSE was about 0.433, compared with 0.476 for the mean baseline. Forward-BIC and Elastic Net were practically tied because their RMSE difference of 0.00017 was much smaller than the variation across geographic folds.

No vehicle available was the most stable selected predictor, but it should be interpreted as a tract-level association and possible proxy, not as a cause of arrests. The regression models also underpredicted the largest Gi* values, and the secondary classifier produced too many false positives to serve as a reliable hotspot rule. The main conclusion is therefore cautious: neighborhood ACS data help, but they do not explain most of the spatial pattern. Future work needs variables that better describe land use, daily activity, institutions, transit, and policing context.

## References

- [1] NYC Open Data. “NYPD Arrests Data (Historic).” https://data.cityofnewyork.us/widgets/8h9b-rp9u
- [2] NYC Open Data. “2020 Census Tracts.” https://data.cityofnewyork.us/City-Government/2020-Census-Tracts/63ge-mke6
- [3] U.S. Census Bureau. “2020-2024 ACS 5-Year Estimates: Data Release.” https://www.census.gov/programs-surveys/acs/news/data-releases/2024/release.html
- [4] New York City Police Department. “NYPD Arrest Incident Level Data Footnotes.” https://data.cityofnewyork.us/api/views/8h9b-rp9u/files/1e24ad70-9ad6-449f-8bae-8e05f3d50533
- [5] Getis, A., and J. K. Ord. “The Analysis of Spatial Association by Use of Distance Statistics.” Geographical Analysis, 24(3), 1992, 189-206.
- [6] Hoerl, A. E., and R. W. Kennard. “Ridge Regression: Biased Estimation for Nonorthogonal Problems.” Technometrics, 12(1), 1970, 55-67.
- [7] Tibshirani, R. “Regression Shrinkage and Selection via the Lasso.” Journal of the Royal Statistical Society: Series B, 58(1), 1996, 267-288.
- [8] Zou, H., and T. Hastie. “Regularization and Variable Selection via the Elastic Net.” Journal of the Royal Statistical Society: Series B, 67(2), 2005, 301-320.
- [9] scikit-learn developers. “Linear Models.” https://scikit-learn.org/stable/modules/linear_model.html
- [10] Rey, S. J., and L. Anselin. “PySAL: A Python Library of Spatial Analytical Methods.” The Review of Regional Studies, 37(1), 2007, 5-27.
