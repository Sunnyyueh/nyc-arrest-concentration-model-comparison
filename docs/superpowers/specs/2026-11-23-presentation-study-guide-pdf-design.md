# Final Project Presentation Study Guide PDF Design

## Purpose

Create one polished PDF that helps a beginner understand the complete final project and prepare for an oral defense. The guide will explain the research workflow in Chinese and provide concise English answers for likely instructor questions.

## Audience and Tone

- Primary audience: the student who completed the project but is still learning the modeling concepts.
- Assumed knowledge: minimal statistics and machine-learning background.
- Tone: patient, concrete, and academically honest.
- Technical terms will be introduced in English, immediately explained in Chinese, and revisited through comparisons and examples.

## Deliverable

- One PDF under `output/pdf/`.
- Target length: approximately 12 to 15 pages.
- Stable filename: `NYC_Arrest_Hotspot_Project_Study_Guide.pdf`.
- Letter-size portrait layout suitable for screen reading and printing.
- Embedded Chinese-capable font, page numbers, consistent section headers, and no clipped or missing glyphs.

## Content Structure

1. **One-page project overview**
   - The research question in plain language.
   - Unit of analysis, predictors, outcome, and the main conclusion.
   - A compact workflow diagram from raw arrest records to model comparison.

2. **Data and target construction**
   - 2025 NYPD arrests, 2020 census tracts, and 2020-2024 ACS five-year estimates.
   - Why the ACS file is a five-year estimate but the arrest outcome uses one calendar year.
   - How arrest points become tract counts.
   - Why Local Getis-Ord Gi* is used instead of raw arrest count.
   - Interpretation of positive, near-zero, and negative Gi* z-scores.

3. **Modeling dataset and preprocessing**
   - 2,243 modeled tracts and 13 ACS predictors.
   - Missing-value handling, transformations, and standardization.
   - Why preprocessing must occur inside training folds.

4. **Model-by-model explanation**
   - Mean Baseline.
   - Full OLS.
   - Forward-BIC OLS.
   - Ridge.
   - Lasso.
   - Elastic Net.
   - PCR.
   - Balanced Logistic Regression as a secondary analysis.
   - Each model receives: purpose, mechanism, strength, weakness, and reason for inclusion.

5. **Model comparison reference table**
   - Whether all variables remain.
   - Whether coefficients are shrunk.
   - Whether exact zeros are possible.
   - Whether the original variables remain directly interpretable.
   - Main tuning parameter.

6. **Tuning and nested grouped cross-validation**
   - Five NTA-grouped outer folds for evaluation.
   - Three grouped inner folds for tuning.
   - Why NTA grouping is preferable to random tract splitting.
   - Alpha, Elastic Net rho, and PCR component count.
   - Difference between evaluation fits and full-data descriptive fits.

7. **How to read the evaluation metrics**
   - RMSE, MAE, and R-squared for regression.
   - ROC-AUC, PR-AUC, precision, recall, and F1 for classification.
   - Why class imbalance makes precision and PR-AUC important.

8. **Actual project results**
   - Baseline RMSE 0.476.
   - Forward-BIC RMSE 0.43264 and R-squared 0.1689.
   - Elastic Net RMSE 0.43281 and R-squared 0.1683.
   - The 0.00017 RMSE difference compared with roughly 0.05 fold-to-fold standard deviation.
   - Why Forward-BIC and Elastic Net are a practical tie.
   - Why limited R-squared and underprediction of extreme positive Gi* values matter.

9. **Coefficient and feature-selection interpretation**
   - Full-data Forward-BIC selects no vehicle available and poverty.
   - Outer-fold selection frequencies for no vehicle, poverty, unemployment, and log population.
   - No-vehicle standardized coefficients across OLS and regularized models.
   - Predictive association versus causation.

10. **Secondary hotspot classification**
    - Only 14 positives among 2,243 tracts.
    - Balanced Logistic Regression and the 0.5 threshold.
    - ROC-AUC 0.821, PR-AUC 0.046, recall 0.714, precision 0.018, and F1 0.036.
    - Why the model is more useful for ranking than precise positive classification.

11. **Likely oral-defense questions**
    - What exactly are you predicting?
    - Why Gi* rather than arrest count?
    - Why regression rather than classification?
    - Why each model was included.
    - Ridge versus Lasso.
    - Lasso versus Forward-BIC.
    - Why Elastic Net is useful with correlated predictors.
    - Why PCR did not necessarily improve prediction.
    - Why standardize predictors.
    - Why nested grouped cross-validation.
    - Why not Random Forest.
    - What the results mean and do not mean.
    - Why low precision can coexist with ROC-AUC 0.821.
    - Main limitations and possible next steps.

12. **English answer scripts and final review sheet**
    - Short, natural English answers rather than memorized textbook definitions.
    - A 30-second project explanation.
    - A 90-second model-comparison explanation.
    - Seven essential sentences to memorize.
    - A final checklist of claims to avoid, especially causal or crime-rate claims.

## Visual Design

- Academic navy, blue, and orange palette consistent with the presentation.
- Short paragraphs, shaded explanation boxes, and comparison tables.
- Chinese text as the primary explanation language.
- English model names and response scripts kept visibly distinct.
- Reuse selected project figures only when they improve understanding: Gi* map, regression performance chart, fold-stability chart, and residual diagnostic figure.
- Captions will explain what the reader should notice instead of merely naming the figure.

## Source of Truth

All figures and numerical results will come from the existing project outputs under `artifacts/`, `report/final_report.md`, and `presentation/model_focused_final_project.md`. No new model results will be invented or recomputed for the guide.

## Validation

- Generate the PDF with ReportLab using an embedded Chinese-capable font.
- Reopen the PDF with `pypdf` or `pdfplumber` to verify page count and extract representative Chinese and English text.
- Render every page to PNG using Poppler.
- Visually inspect all rendered pages for clipped text, missing Chinese glyphs, overcrowded tables, incorrect page breaks, and low-resolution figures.
- Confirm the final file is written to the main project `output/pdf/` directory.

