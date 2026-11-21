# Model-Focused Final Project Presentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify a 12-slide, editable, English PowerPoint presentation for a 15-minute CS655 final-project talk that gives most of its time to models, validation, tuning, comparison, coefficient behavior, and prediction errors.

**Architecture:** Author the deck as a native ChatGPT Spaces presentation with editable text, tables, and diagrams. Upload six verified project figures as image evidence, construct the slides in small committed batches, add speaker notes, and validate the saved artifact through structural inspection and full-slide rendering. Keep a version-controlled Markdown content manifest in the repository so the presentation copy, data values, notes, and asset choices remain reproducible.

**Tech Stack:** ChatGPT Spaces presentation artifact, `@oai/artifact-tool` presentation API, existing PNG model figures, Markdown content manifest, git.

## Global Constraints

- The deck must contain exactly 12 slides, including the title slide.
- The canvas must use a 16:9 aspect ratio.
- The presentation language must be English.
- Only one slide may focus primarily on data.
- At least seven slides must focus on modeling, validation, model results, coefficients, errors, or limitations.
- Use a clean academic style with navy `#16324F`, blue `#2E86AB`, orange `#F18F01`, muted red `#C73E1D`, pale blue `#EAF3F7`, and white.
- Use Arial throughout; use at least 32-point slide titles and at least 18-point body text whenever possible.
- Keep the title slide minimal.
- Reuse verified project figures; do not add decorative stock photography.
- Keep tables and validation diagrams editable as native presentation objects.
- Include concise speaker notes on every content slide.
- Numeric values must match the final report artifacts.
- Deliver the saved Spaces presentation; the user can export it as `.pptx` from the viewer.

---

### Task 1: Create the Presentation Content Manifest

**Files:**
- Create: `presentation/model_focused_final_project.md`
- Source: `report/final_report.md`
- Source: `artifacts/tables/regression_metrics.csv`
- Source: `artifacts/tables/classification_metrics.csv`
- Source: `artifacts/tables/forward_bic_selection_frequency.csv`

**Interfaces:**
- Consumes: verified report prose and model-result tables.
- Produces: twelve numbered slide sections with exact visible copy, speaker notes, asset filenames, and source notes.

- [ ] **Step 1: Write the content manifest**

Create twelve `## Slide N — Title` sections. Use this exact content outline:

```markdown
## Slide 1 — Explaining and Predicting Spatial Concentrations of Arrests in New York City

Subtitle: A comparison of linear, regularized, dimension-reduction, and classification models
Meta: Sunny Yueh | CS655 Final Project | November 2026

## Slide 2 — Research Question and Target

Question: How well can ACS socioeconomic and housing characteristics predict the spatial concentration of 2025 arrests across New York City census tracts?
Target: Local Getis–Ord Gi* z-score from tract arrest counts and Queen-contiguity neighbors.
Asset: artifacts/figures/gi_zscore_map.png

## Slide 3 — Data and Modeling Variables

278,953 valid 2025 arrest records
2,325 census tracts with exact ACS matches
2,243 modeling tracts after excluding zero-population tracts
13 ACS predictors; 14 Gi* hotspots

## Slide 4 — Nested Grouped Validation

Outer loop: 5 NTA-grouped folds for model evaluation
Inner loop: 3 grouped folds for Ridge, Lasso, Elastic Net, and PCR tuning
Inside each training fold: imputation, standardization, selection or PCA, model fitting

## Slide 5 — Models Compared

Mean Baseline: tests whether features improve on a constant prediction
Full OLS: interpretable coefficient benchmark
Forward-BIC OLS: discrete variable selection with a model-size penalty
Ridge: continuous L2 shrinkage
Lasso: sparse L1 shrinkage
Elastic Net: combines L1 sparsity and L2 stabilization
PCR: predicts from orthogonal principal components

## Slide 6 — Tuning and Model Complexity

Ridge alpha: 0.1, 1, 10, 100
Lasso alpha: 0.001, 0.01, 0.05, 0.1
Elastic Net alpha: 0.001, 0.01, 0.05, 0.1; rho: 0.25, 0.50, 0.75
PCR components: 4, 6, 8, 10, 12
Descriptive full fits: Ridge 100; Lasso 0.01; Elastic Net 0.05 and rho 0.50; PCR 12

## Slide 7 — Overall Model Performance

Forward-BIC OLS: RMSE 0.433; R2 0.169; 2 predictors
Elastic Net: RMSE 0.433; R2 0.168; 4 nonzero coefficients
Mean Baseline: RMSE 0.476
Asset: artifacts/figures/regression_metrics.png

## Slide 8 — Fold-to-Fold Stability

The exact RMSE difference between Forward-BIC OLS and Elastic Net is 0.00017.
Their fold RMSE standard deviations are approximately 0.052 and 0.051.
The ranking changes slightly across folds, so the two leading models are practically tied.
Asset: artifacts/figures/regression_fold_rmse.png

## Slide 9 — Selection and Coefficient Shrinkage

Forward-BIC full fit: no vehicle available and poverty
Outer-fold selection: no vehicle 5/5; poverty 3/5; unemployment 2/5; log population 1/5
No-vehicle standardized coefficients: OLS 0.165; Forward-BIC 0.179; Ridge 0.143; Lasso 0.160; Elastic Net 0.146
Asset: artifacts/figures/forward_bic_selection_frequency.png

## Slide 10 — Prediction Errors and Spatial Residuals

Forward-BIC OLS follows the center of the Gi* distribution but underpredicts extreme positive values.
Residual = observed Gi* minus out-of-fold predicted Gi*.
Red indicates underprediction; blue indicates overprediction.
Assets: artifacts/figures/best_model_scatter.png; artifacts/figures/best_model_residual_map.png

## Slide 11 — Secondary Hotspot Classifier

Balanced logistic regression; 14 positive tracts out of 2,243
ROC-AUC 0.821; PR-AUC 0.046
Precision 0.018; recall 0.714; F1 0.036
Interpretation: ranking is useful, but the 0.5 rule produces too many false positives.

## Slide 12 — Conclusions and Limitations

Forward-BIC OLS and Elastic Net reach essentially the same prediction error.
ACS variables explain about 17% of out-of-fold Gi* variation.
The models miss rare spatial extremes and omit land use, transit, institutions, and daytime population.
Arrest data reflect events and institutional decisions, so the results should not guide enforcement or label communities.
```

Add 70–120 words of speaker notes to slides 2–12. Keep slide 1 notes under 40 words. Allocate approximately 3 minutes to slides 1–3, 4 minutes to slides 4–6, 6 minutes to slides 7–10, and 2 minutes to slides 11–12.

- [ ] **Step 2: Verify manifest structure and values**

Run:

```bash
test "$(rg -c '^## Slide [0-9]+ —' presentation/model_focused_final_project.md)" -eq 12
rg -n '0\.433|0\.476|0\.821|0\.018|2,243|13 ACS predictors' presentation/model_focused_final_project.md
rg -n 'T[B]D|TO[D]O|PLACEHOL[D]ER|FIXM[E]' presentation/model_focused_final_project.md && exit 1 || true
```

Expected: twelve slide sections, all required values found, and no placeholder text.

- [ ] **Step 3: Commit the content manifest**

```bash
git add presentation/model_focused_final_project.md
git commit -m "docs: script model-focused final presentation"
```

---

### Task 2: Create the Spaces Presentation and Upload Evidence Figures

**Files:**
- Read: `presentation/model_focused_final_project.md`
- Read: `artifacts/figures/gi_zscore_map.png`
- Read: `artifacts/figures/regression_metrics.png`
- Read: `artifacts/figures/regression_fold_rmse.png`
- Read: `artifacts/figures/forward_bic_selection_frequency.png`
- Read: `artifacts/figures/best_model_scatter.png`
- Read: `artifacts/figures/best_model_residual_map.png`

**Interfaces:**
- Consumes: the manifest and six local PNG files.
- Produces: a private Spaces presentation Page ID and six `library-file:` image references.

- [ ] **Step 1: Create the blank presentation**

Call `chatgpt_space_create_presentation` with title `NYC Arrest Hotspot Model Comparison` and a new idempotency key. Omit destination IDs so the deck remains private. Record the returned Page ID and canonical URL.

- [ ] **Step 2: Build and render the cover slide**

Use `chatgpt_space_execute_artifact_code` on slide 0. Set a navy background, add the project title in editable white 42-point Arial, add the subtitle in 22-point pale blue, add the student/course/date line in 17-point white, and add a thin orange rule. Set short speaker notes. Render slide 0 in the same callback.

Use this geometry:

```javascript
const slide = presentation.slides.getItem(0);
slide.background.fill = "#16324F";
const title = slide.shapes.add({
  geometry: "textbox",
  position: { left: 78, top: 140, width: 1080, height: 190 },
  fill: "none",
  line: { fill: "none", width: 0 },
});
title.text = "Explaining and Predicting Spatial\nConcentrations of Arrests in New York City";
title.text.style = { typeface: "Arial", fontSize: "42pt", bold: true, color: "#FFFFFF" };
```

Expected: the edit status is `committed`, and the rendered cover has no clipping or overlap.

- [ ] **Step 3: Upload the six evidence figures**

Call `chatgpt_space_upload_artifact_images` in two batches of three files. Preserve each returned `library-file:` URI in a mapping keyed by filename.

Expected: all six items return `status: uploaded` with nonempty references.

---

### Task 3: Author Slides 2–4

**Files:**
- Read: `presentation/model_focused_final_project.md`

**Interfaces:**
- Consumes: Page ID, Gi* map image reference, slide copy, and notes.
- Produces: slides 2–4 and a reusable visual language for content slides.

- [ ] **Step 1: Add shared slide helpers in the callback**

For each authoring callback, define local helpers `addTitle(slide, text)`, `addBodyText(slide, text, position, options)`, `addFooter(slide, text)`, and `addStat(slide, value, label, position)`. Use white backgrounds, navy titles, dark-gray body text, blue emphasis, orange highlights, and a 24-pixel left page margin after the 64-pixel outer margin.

- [ ] **Step 2: Build slide 2**

Use a 42% text and 58% image layout. Place the research question and a two-line target definition on the left. Place the Gi* map on the right with `fit: "contain"`. Add a small source line at the bottom. Add 70–120 words of speaker notes.

- [ ] **Step 3: Build slide 3**

Use one sentence describing the three sources across the top. Below it, create four large editable statistics: `278,953`, `2,325`, `2,243`, and `13 + 14`, with concise labels. Add one line explaining that the project uses 13 ACS predictors and 14 hotspot positives. Do not add another data figure.

- [ ] **Step 4: Build slide 4**

Create an editable validation diagram with three horizontal stages: outer NTA-grouped split, inner grouped tuning, and untouched outer-fold prediction. Use straight connectors and place the preprocessing steps inside the training stage. Add the phrase `Pooled out-of-fold metrics` as the final output. Add speaker notes that explicitly contrast nested evaluation with full-data descriptive fits.

- [ ] **Step 5: Inspect and render slides 2–4**

Call `chatgpt_space_inspect_artifact` to return slide titles, text boxes, notes, and positions for slides 1–3. Then render slides 1–3. Expected: no text box exceeds slide boundaries, all notes are nonempty, and the Gi* map is readable.

---

### Task 4: Author Slides 5–8

**Files:**
- Read: `presentation/model_focused_final_project.md`

**Interfaces:**
- Consumes: model copy and the RMSE figure references.
- Produces: four model-centered slides, including two native tables.

- [ ] **Step 1: Build slide 5**

Use a flat two-column composition. Put the baseline and OLS family on the left; put regularized models and PCR on the right. Each model receives a bold model name and one short explanatory sentence. Use no more than seven descriptions and no decorative cards.

- [ ] **Step 2: Build slide 6**

Create a native four-column table with headers `Model`, `Values tested`, `Control`, and `Full fit`. Use the exact tuning grids from the manifest. Add a short note that outer-fold choices may differ because every training sample changes.

- [ ] **Step 3: Build slide 7**

Place the RMSE image on the left two-thirds of the slide. On the right, create a native three-row result table for Forward-BIC OLS, Elastic Net, and Mean Baseline. Use RMSE, R2, and complexity. Add a blue callout stating `0.00017 RMSE difference between the leading models`.

- [ ] **Step 4: Build slide 8**

Place the fold-RMSE distribution image across the lower 70% of the slide. Above it, add one sentence: `Fold variation is much larger than the gap between the two leading models.` Add two small labels for fold SD values 0.052 and 0.051. Keep the chart legend unobstructed.

- [ ] **Step 5: Inspect and render slides 5–8**

Inspect slide titles, native tables, text, and notes for slides 4–7. Render those slides and verify that the tuning table uses at least 18-point text, all chart labels are readable, and no slide has more than one main message.

---

### Task 5: Author Slides 9–12

**Files:**
- Read: `presentation/model_focused_final_project.md`

**Interfaces:**
- Consumes: selection, scatter, and residual-map references plus classifier metrics.
- Produces: four concluding slides and complete speaker notes.

- [ ] **Step 1: Build slide 9**

Place the Forward-BIC selection-frequency image on the left. On the right, create a compact native coefficient table with columns `OLS`, `Forward-BIC`, `Ridge`, `Lasso`, and `Elastic Net` and one row for `No vehicle`. Add a two-sentence explanation of discrete selection versus continuous shrinkage. Include a visible `Predictive association, not a causal effect` caveat.

- [ ] **Step 2: Build slide 10**

Place the observed-versus-predicted figure on the left and the residual map on the right at equal visual height. Add one concise statement above the figures and a small legend below: `Red = underprediction; blue = overprediction`. Add a note that the map is descriptive and does not replace a residual spatial-autocorrelation test.

- [ ] **Step 3: Build slide 11**

Create a native six-column classifier table for model, ROC-AUC, PR-AUC, precision, recall, and F1. Above it, state `14 positive tracts out of 2,243`. Below it, contrast recall 0.714 with precision 0.018 in two short sentences.

- [ ] **Step 4: Build slide 12**

Use a simple conclusion layout with one large quantitative takeaway on the left and three concise limitations on the right. Include `RMSE 0.433 vs. 0.476 baseline` and `about 17% of out-of-fold variation explained`. End with a responsible-use statement. Do not add a separate thank-you slide because the total must remain 12.

- [ ] **Step 5: Inspect and render slides 9–12**

Inspect slide titles, text, tables, image frames, and notes for slides 8–11. Render all four and verify that the two figures on slide 10 remain readable at presentation scale.

---

### Task 6: Validate and Repair the Complete Deck

**Files:**
- Read: `presentation/model_focused_final_project.md`
- Read: `docs/superpowers/specs/2026-11-21-model-focused-presentation-design.md`

**Interfaces:**
- Consumes: the complete saved Spaces presentation.
- Produces: a verified 12-slide presentation ready for export to `.pptx` by the user.

- [ ] **Step 1: Run structural inspection**

Call `chatgpt_space_inspect_artifact` and return:

```javascript
async ({ presentation }) => {
  const slides = presentation.slides.items;
  const titleRows = await presentation.inspect({
    select: "$.slides[*].elements[*]",
    include: ["id", "text", "position", "style"],
  });
  return {
    slideCount: slides.length,
    notes: slides.map((slide, index) => ({ index, notes: slide.speakerNotes.text })),
    titles: titleRows.records.filter(row => row.text && row.position && row.position.top < 110),
  };
}
```

Expected: `slideCount` equals 12, every slide has a title, slides 2–12 have nonempty notes, and the canvas remains 16:9.

- [ ] **Step 2: Render the deck overview**

Render a montage of all 12 slides. Check narrative flow, title consistency, color consistency, and the balance of dense and simple slides.

- [ ] **Step 3: Render and inspect every slide individually**

Render slides in batches `[0,1,2,3]`, `[4,5,6,7]`, and `[8,9,10,11]`. Inspect each slide at full size for clipping, overlap, unreadable labels, broken image aspect ratios, inconsistent spacing, or weak contrast.

- [ ] **Step 4: Repair defects and re-render affected slides**

Use new idempotency keys for each repair callback. Re-render every changed slide and repeat the relevant structural inspection. Do not reduce body text below 18 points unless the slide remains unreadable after cutting copy or adjusting layout.

- [ ] **Step 5: Verify factual values**

Compare visible slide values with:

```text
Forward-BIC OLS RMSE 0.433, R2 0.169, 2 predictors
Elastic Net RMSE 0.433, R2 0.168, 4 nonzero coefficients
Mean Baseline RMSE 0.476
Classifier ROC-AUC 0.821, PR-AUC 0.046, precision 0.018, recall 0.714, F1 0.036
2,243 modeling tracts, 13 predictors, 14 hotspots
```

Expected: all displayed values match exactly.

- [ ] **Step 6: Commit the implementation plan and final source manifest state**

```bash
git add docs/superpowers/plans/2026-11-21-model-focused-presentation.md presentation/model_focused_final_project.md
git commit -m "docs: plan and script model-focused presentation"
```

---

### Task 7: Deliver the Saved Presentation

**Files:**
- No additional local files.

**Interfaces:**
- Consumes: verified Spaces Page ID, artifact reference or canonical URL.
- Produces: one live presentation citation in the final response.

- [ ] **Step 1: Confirm the final saved artifact**

Inspect the presentation once more for slide count and title list without modifying it. Record the final Page ID and canonical presentation reference.

- [ ] **Step 2: Deliver the presentation**

Return the saved presentation exactly once with `purpose="output"`, `mode="live"`, `artifact_kind="presentation"`, and the verified Page ID. Tell the user that the viewer can export the deck as a `.pptx`. Do not deliver temporary renders or validation records.
