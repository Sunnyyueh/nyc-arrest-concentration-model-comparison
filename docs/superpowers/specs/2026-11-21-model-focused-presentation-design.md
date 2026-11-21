# Model-Focused Final Project Presentation Design

## Purpose

Create an editable English PowerPoint presentation for a 15-minute CS655 final-project presentation. The deck should spend little time describing the datasets and devote most of the presentation to model choice, validation, tuning, comparison, coefficient behavior, prediction errors, and interpretation.

## Audience and Delivery

- Audience: the CS655 instructor and classmates.
- Length: 12 slides in total, including the title slide.
- Speaking time: approximately 15 minutes.
- Language: English.
- Format: editable 16:9 PowerPoint (`.pptx`).
- Speaker notes: brief notes on each content slide, written to support a natural presentation rather than a scripted reading.

## Storyline

The presentation begins with the research question and target, compresses data and preprocessing into one slide, and then moves quickly into the modeling decisions. The main narrative is that several linear and regularized models reach similar predictive performance, while nested grouped validation and coefficient diagnostics explain why the apparent winner should not be overstated.

## Slide Plan

1. **Title**
   - Project title, subtitle, student name, course, and date.
   - Minimal layout with no dense summary text.

2. **Research Question and Target**
   - State the main prediction question.
   - Explain the Local Getis–Ord Gi* z-score as the primary target.
   - Include the Gi* map as the main visual.

3. **Data and Modeling Variables**
   - Summarize 2025 NYPD arrests, 2020 census tracts, and 2020–2024 ACS estimates.
   - Show the final sample size, number of predictors, and hotspot count.
   - Limit the data discussion to one slide.

4. **Validation Design**
   - Explain five outer folds grouped by NTA.
   - Show three grouped inner folds for Ridge, Lasso, Elastic Net, and PCR tuning.
   - Clarify that preprocessing, feature selection, and tuning occur inside the training data.

5. **Models Compared**
   - Organize the seven regression specifications by purpose:
     - Mean baseline.
     - Full OLS and Forward-BIC OLS.
     - Ridge, Lasso, and Elastic Net.
     - PCR.
   - Explain what question each model adds to the comparison.

6. **Tuning and Model Complexity**
   - Present the tested regularization and PCR grids in a compact editable table.
   - Explain how α, the Elastic Net mixing parameter, and component count affect complexity.
   - Show the selected full-data settings only as descriptive supporting information.

7. **Overall Model Performance**
   - Use the RMSE comparison chart and a compact editable result table.
   - Emphasize that Forward-BIC OLS and Elastic Net are effectively tied.
   - Compare all feature models with the mean baseline.

8. **Fold-to-Fold Stability**
   - Use the outer-fold RMSE distribution figure.
   - Explain that fold variation is much larger than the difference between the two leading models.
   - Avoid naming a decisive winner based on the third decimal place.

9. **Variable Selection and Coefficient Shrinkage**
   - Use the Forward-BIC selection-frequency chart and a focused coefficient comparison.
   - Contrast discrete Forward-BIC selection with Ridge shrinkage and Lasso/Elastic Net sparsity.
   - Highlight the stability of the no-vehicle predictor without making a causal claim.

10. **Prediction Errors and Spatial Residuals**
    - Use the observed-versus-predicted plot and the residual map.
    - Show that the best model underpredicts extreme positive Gi* values.
    - Explain red and blue residual directions and retain the spatial-autocorrelation caveat.

11. **Secondary Hotspot Classifier**
    - Summarize the balanced logistic-regression result.
    - Show ROC-AUC, PR-AUC, precision, recall, and F1 in a compact editable table.
    - Explain why high recall and extremely low precision limit practical use.

12. **Conclusions and Limitations**
    - Summarize the near tie between Forward-BIC OLS and Elastic Net.
    - State that ACS variables explain a limited share of out-of-fold Gi* variation.
    - Identify omitted land-use, transit, institutional, and daytime-population information as the main next step.
    - End with the responsible-use limitation concerning arrest data.

## Visual Design

- Use a clean academic style consistent with the report: navy, medium blue, orange, muted red, and white.
- Use one main composition per slide rather than dashboard-style card grids.
- Use at least 32-point slide titles and at least 18-point body text whenever possible.
- Keep the title slide minimal.
- Reuse existing project figures for empirical evidence; do not add decorative stock photography.
- Keep tables and simple diagrams editable as native PowerPoint objects.
- Use existing maps and analysis plots as image evidence, with concise captions and source notes.
- Use direct, natural language and avoid slogans, filler subtitles, and generic AI-style summaries.

## Timing

- Slides 1–3: about 3 minutes total.
- Slides 4–6: about 4 minutes total.
- Slides 7–10: about 6 minutes total.
- Slides 11–12: about 2 minutes total.

The speaker notes should reinforce this allocation and prevent the data slide from expanding beyond its intended role.

## Source Material

The presentation will use the final report, model result tables, and figures already generated in the project. No new model fitting or external data collection is required. Numeric values must match the verified report artifacts.

## Validation

- Confirm exactly 12 slides and a 16:9 layout.
- Confirm the model-performance numbers match the report tables.
- Confirm all titles, body text, legends, labels, and citations fit inside slide boundaries.
- Render the complete deck and inspect every slide for clipping, overlap, poor contrast, or unreadable text.
- Confirm native tables and diagrams remain editable.
- Deliver only the final `.pptx` file.

## Acceptance Criteria

- Only one slide focuses primarily on data.
- At least seven slides focus on modeling, validation, model results, coefficients, errors, or limitations.
- The deck explains why the leading models are practically tied.
- The deck shows both predictive performance and model interpretation.
- The presentation can be delivered clearly in approximately 15 minutes.
- The final PowerPoint has no clipped elements, unexplained blank space, or unreadable labels.
