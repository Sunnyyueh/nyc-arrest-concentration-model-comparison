# Result Visuals Report Enhancement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add fold-level comparison, selection stability, and spatial residual visuals to the editable final-project report.

**Architecture:** Extend the existing visualization module with three focused plotting functions. Build their input tables from the already saved nested grouped cross-validation results in `run_analysis.py`, then insert the artifacts into the Markdown report and both document builders.

**Tech Stack:** Python 3.12, pandas, NumPy, GeoPandas, Matplotlib, seaborn, python-docx, pytest, Ruff, bundled document renderer.

## Global Constraints

- Do not change the fitted models, targets, predictors, or validation design.
- Use existing nested grouped cross-validation outputs.
- Add at most four report pages.
- Keep the current body and figure-label font sizes.
- Define residual as observed Gi* minus predicted Gi*.
- Red residuals indicate underprediction; blue residuals indicate overprediction.
- Render and visually inspect every final Word page.

---

### Task 1: Add Tested Result Visualizations

**Files:**
- Create: `tests/test_visualization.py`
- Modify: `src/monroe_ml/visualization.py`

**Interfaces:**
- Produces: `save_fold_rmse_plot(fold_metrics, pooled_metrics, path) -> None`.
- Produces: `save_selection_frequency(selection_frequency, path) -> None`.
- Produces: `save_residual_map(tracts, residuals, model_name, path) -> None`.

- [ ] **Step 1: Write failing tests**

Create synthetic fold metrics, pooled metrics, a three-row selection-frequency frame, and a two-polygon GeoDataFrame. Call each function and assert that its output PNG exists and is larger than 1,000 bytes.

- [ ] **Step 2: Verify RED**

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/test_visualization.py -v`

Expected: import failure because the three functions do not exist.

- [ ] **Step 3: Implement the plots**

Use a shared horizontal RMSE scale with fold circles and pooled diamonds; a horizontal 1-to-5 frequency bar chart with count labels; and a diverging tract map centered at zero with symmetric 98th-percentile limits.

- [ ] **Step 4: Verify GREEN**

Run: `PYTHONPATH=src .venv/bin/python -m pytest tests/test_visualization.py -v`

Expected: all three visualization tests pass.

- [ ] **Step 5: Commit**

```bash
git add tests/test_visualization.py src/monroe_ml/visualization.py
git commit -m "feat: add fold stability and residual visuals"
```

### Task 2: Publish the New Analysis Artifacts

**Files:**
- Modify: `scripts/run_analysis.py`

**Interfaces:**
- Consumes: `RegressionEvaluation.fold_metrics`, `RegressionEvaluation.best_params`, and out-of-fold predictions.
- Produces: `regression_fold_rmse_table.csv`, `forward_bic_selection_frequency.csv`, and three PNG files named in the design spec.

- [ ] **Step 1: Add artifact construction**

Pivot fold metrics to seven model rows by five fold columns. Count Forward-BIC selected features across `best_params["Forward-BIC OLS"]["outer_folds"]`. Calculate the best-model residual series from observed minus predicted values.

- [ ] **Step 2: Save CSV and PNG outputs**

Call the three tested visualization functions and save the two compact tables.

- [ ] **Step 3: Run the complete analysis**

Run: `PYTHONPATH=src .venv/bin/python scripts/run_analysis.py --permutations 99`

Expected: exit 0 with the same seven-model metrics as the previous run.

- [ ] **Step 4: Validate artifacts**

Run a Python assertion that the fold table is 7 by 6 including model name, selection counts are between 1 and 5, and all three PNGs exceed 1,000 bytes.

- [ ] **Step 5: Commit**

```bash
git add scripts/run_analysis.py
git commit -m "feat: publish model result stability artifacts"
```

### Task 3: Insert Visuals into the Editable Report

**Files:**
- Modify: `report/final_report.md`
- Modify: `scripts/build_docx.py`
- Modify: `scripts/build_report.py`
- Modify: `README.md`
- Create: `output/docx/NYC_Arrest_Hotspot_Final_Project_Visual_Results.docx`

**Interfaces:**
- Consumes: the two new CSV files and three PNG files.
- Produces: a revised editable Word report with sequential figure and table numbering.

- [ ] **Step 1: Add the fold RMSE table builders**

Support `[[TABLE:fold_rmse]]` in both document builders. Use columns Model and Fold 1 through Fold 5, three-decimal formatting, dark-blue header, alternating rows, and a repeated header if split.

- [ ] **Step 2: Update report narrative and markers**

Insert the fold stability plot/table after the main model comparison, the residual map after the prediction scatter, and the selection-frequency plot before the coefficient table. Explain that model ordering changes slightly by fold, no vehicle is selected in all five folds, and residual clusters are descriptive rather than a formal spatial autocorrelation test.

- [ ] **Step 3: Renumber captions**

Use six tables and nine figures in sequential order.

- [ ] **Step 4: Build the new Word file**

Run:

```bash
/Users/sunnyyueh/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
  scripts/build_docx.py \
  --output output/docx/NYC_Arrest_Hotspot_Final_Project_Visual_Results.docx
```

- [ ] **Step 5: Render and inspect every page**

Use the canonical `render_docx.py` in a fresh temporary directory. Inspect all page PNGs for clipping, overlap, small legends, awkward blank pages, and caption separation. Revise and rerender until clean.

- [ ] **Step 6: Run final verification**

Run the full pytest suite, Ruff, artifact schema assertions, DOCX structure checks, and the document accessibility audit.

- [ ] **Step 7: Commit**

```bash
git add README.md report/final_report.md scripts/build_docx.py scripts/build_report.py \
  output/docx/NYC_Arrest_Hotspot_Final_Project_Visual_Results.docx
git commit -m "docs: add visual model result comparisons"
```
