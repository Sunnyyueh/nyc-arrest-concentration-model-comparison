# Model Comparison Report Revision Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Strengthen the NYC arrest-hotspot final project with leakage-safe model comparison, coefficient diagnostics, and a natural, editable Word report.

**Architecture:** Keep the existing geospatial data preparation and secondary classifier. Extend `models.py` with a sklearn-compatible Forward-BIC selector, manual nested grouped regression evaluation, collinearity diagnostics, and coefficient paths. Save the resulting tables and figures through the existing analysis script, then render the Markdown report into a verified DOCX.

**Tech Stack:** Python 3.12, pandas, NumPy, scikit-learn, statsmodels, GeoPandas, Matplotlib, seaborn, python-docx, pytest, Ruff, LibreOffice/Poppler through the bundled document runtime.

## Global Constraints

- Use 2025 NYPD arrests and 2020-2024 ACS five-year tract estimates.
- Use NTA-grouped outer folds for every reported regression prediction.
- Keep imputation, scaling, PCA, tuning, and Forward-BIC selection inside the fitted training pipeline.
- Distinguish out-of-fold evaluation from the full-data models used for coefficient interpretation.
- Treat the logistic hotspot classifier as a secondary analysis.
- Use concrete student research prose without causal claims or generic “AI” phrasing.
- Build an editable DOCX with native equations and verify every rendered page.

---

## File Map

- `src/monroe_ml/models.py`: selectors, nested evaluation, coefficients, diagnostics, and paths.
- `tests/test_models.py`: behavioral tests for the expanded analysis.
- `src/monroe_ml/visualization.py`: model metric and regularization path figures.
- `scripts/run_analysis.py`: artifact integration.
- `report/final_report.md`: revised report narrative and artifact markers.
- `scripts/build_docx.py`: Word tables, figures, title-page wording, and output filename.
- `README.md`: current run and output instructions.

### Task 1: Add Forward-BIC Selection and Diagnostic Tests

**Files:**
- Modify: `tests/test_models.py`
- Modify: `src/monroe_ml/models.py`

**Interfaces:**
- Produces: `ForwardBICSelector.fit(X, y)`, `selected_indices_`, and `transform(X)`.
- Produces: `compute_collinearity_diagnostics(features) -> CollinearityDiagnostics`.
- Produces: `compute_regularization_paths(features, target, alphas=None) -> pd.DataFrame`.

- [ ] **Step 1: Write failing tests**

Add tests that fit `ForwardBICSelector` to a synthetic signal, assert at least the known signal feature is selected, assert transformed width matches `selected_indices_`, assert all VIF values and the condition number are finite, and assert the path output contains `Ridge` and `Lasso` with one row per feature/alpha/model.

- [ ] **Step 2: Run the focused tests and confirm RED**

Run: `.venv/bin/python -m pytest tests/test_models.py -k "forward_bic or collinearity or regularization_paths" -v`

Expected: collection errors because the new interfaces do not exist.

- [ ] **Step 3: Implement the minimal analysis helpers**

Implement a `TransformerMixin` selector that standard sklearn cloning can use. Its forward loop compares statsmodels OLS BIC values beginning with an intercept-only design and stops when the best candidate does not improve BIC. Implement diagnostics on median-imputed, standardized inputs using `variance_inflation_factor` and `np.linalg.cond(X.T @ X)`. Implement standardized Ridge/Lasso coefficient paths over a fixed logarithmic alpha grid.

- [ ] **Step 4: Run the focused tests and confirm GREEN**

Run: `.venv/bin/python -m pytest tests/test_models.py -k "forward_bic or collinearity or regularization_paths" -v`

Expected: all selected tests pass.

- [ ] **Step 5: Commit**

Run:

```bash
git add tests/test_models.py src/monroe_ml/models.py
git commit -m "feat: add model selection and coefficient diagnostics"
```

### Task 2: Replace Regression Evaluation with Nested Grouped Cross-Validation

**Files:**
- Modify: `tests/test_models.py`
- Modify: `src/monroe_ml/models.py`

**Interfaces:**
- Consumes: `ForwardBICSelector` from Task 1.
- Produces: `RegressionEvaluation(metrics, fold_metrics, predictions, best_params, fitted_models)`.
- Produces metrics columns `model`, `rmse`, `rmse_sd`, `mae`, `r2`, and `complexity`.

- [ ] **Step 1: Change the regression test to expect seven models**

The expected model names are `Mean Baseline`, `Full OLS`, `Forward-BIC OLS`, `Ridge`, `Lasso`, `Elastic Net`, and `PCR`. Assert seven prediction columns, five required metric columns, one fold row per model/outer fold, and JSON-serializable parameter records.

- [ ] **Step 2: Run the regression test and confirm RED**

Run: `.venv/bin/python -m pytest tests/test_models.py::test_regression_evaluation_returns_all_course_models -v`

Expected: failure because the current evaluator returns only five models and no fold results.

- [ ] **Step 3: Implement manual nested grouped evaluation**

Add `DummyRegressor(strategy="mean")`, rename OLS to `Full OLS`, and add a pipeline containing `ForwardBICSelector`. For each outer split, fit untuned models directly and tune Ridge, Lasso, Elastic Net, and PCR with an inner `GroupKFold`. Store outer predictions and fold RMSE. Fit each model once more on all data for descriptive coefficients, recording full-fit and outer-fold hyperparameters.

- [ ] **Step 4: Map Forward-BIC coefficients to original features**

Update `extract_standardized_coefficients` so baseline is omitted, PCR is back-projected, and Forward-BIC coefficients are inserted into a zero-filled vector at `selected_indices_`.

- [ ] **Step 5: Run all model tests and confirm GREEN**

Run: `.venv/bin/python -m pytest tests/test_models.py -v`

Expected: all model tests pass.

- [ ] **Step 6: Commit**

Run:

```bash
git add tests/test_models.py src/monroe_ml/models.py
git commit -m "feat: evaluate regression models with nested grouped cv"
```

### Task 3: Integrate New Artifacts and Visuals

**Files:**
- Modify: `tests/test_models.py`
- Modify: `src/monroe_ml/visualization.py`
- Modify: `scripts/run_analysis.py`

**Interfaces:**
- Consumes: regression fold metrics, diagnostics, paths, and coefficients.
- Produces: `regression_fold_metrics.csv`, `collinearity_diagnostics.csv`, `diagnostic_summary.json`, `coefficient_focus.csv`, and `coefficient_paths.png`.

- [ ] **Step 1: Add a failing coefficient-focus assertion**

Assert that the full fitted coefficient frame contains `Full OLS`, `Forward-BIC OLS`, `Ridge`, `Lasso`, `Elastic Net`, and `PCR`, and no `Mean Baseline` column.

- [ ] **Step 2: Run the focused test and confirm RED if mapping is incomplete**

Run: `.venv/bin/python -m pytest tests/test_models.py::test_extract_standardized_coefficients_handles_selection_and_pcr -v`

Expected: failure until the final mapping is complete; otherwise record the passing regression safeguard.

- [ ] **Step 3: Add the coefficient path figure**

Create `save_coefficient_paths(paths, path)`, with side-by-side Ridge and Lasso panels, logarithmic alpha axes, a zero reference line, and compact legends outside the plotting area.

- [ ] **Step 4: Save all new analysis artifacts**

Update `run_analysis.py` to compute and save fold metrics, VIFs, condition number, coefficient paths, a focused coefficient table, and the new figure. Preserve the existing audit, maps, classification results, scatter plot, and heatmap.

- [ ] **Step 5: Run the full analysis**

Run: `.venv/bin/python scripts/run_analysis.py --permutations 99`

Expected: the command exits successfully and prints a seven-row regression table.

- [ ] **Step 6: Validate artifact schemas**

Run a short Python check asserting seven models, finite metrics, seven outer fold rows per model set, thirteen VIF rows, and non-empty coefficient paths.

- [ ] **Step 7: Commit**

Run:

```bash
git add src/monroe_ml/visualization.py scripts/run_analysis.py tests/test_models.py artifacts
git commit -m "feat: publish expanded model comparison artifacts"
```

### Task 4: Rewrite the Report and Word Builder

**Files:**
- Modify: `report/final_report.md`
- Modify: `scripts/build_docx.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: saved CSV, JSON, and PNG artifacts.
- Produces: `output/docx/NYC_Arrest_Hotspot_Final_Project_Revised.docx`.

- [ ] **Step 1: Rewrite the report around actual results**

Keep the existing research question and data description, but explain the mean baseline, Forward-BIC selection, nested grouped folds, VIF/condition number, coefficient shrinkage, and the size of the observed performance differences. Use direct student voice for decisions, report exact metrics, and state that the results are predictive associations rather than causal effects.

- [ ] **Step 2: Add report markers for new evidence**

Insert `[[TABLE:diagnostics]]`, `[[TABLE:coefficient_comparison]]`, and `[[FIGURE:coefficient_paths.png|...]]` in the relevant sections.

- [ ] **Step 3: Extend the DOCX table builder**

Render the seven-model comparison with RMSE SD and complexity, a compact VIF/condition-number table, and the focused coefficient comparison. Update table numbering and title-page wording to seven regression models plus the secondary classifier.

- [ ] **Step 4: Build the revised editable Word document**

Run:

```bash
.venv/bin/python scripts/build_docx.py \
  --output output/docx/NYC_Arrest_Hotspot_Final_Project_Revised.docx
```

Expected: a non-empty DOCX at the requested path.

- [ ] **Step 5: Commit**

Run:

```bash
git add report/final_report.md scripts/build_docx.py README.md output/docx/NYC_Arrest_Hotspot_Final_Project_Revised.docx
git commit -m "docs: revise final report model comparison"
```

### Task 5: Verify Code and the Final Document

**Files:**
- Verify: `output/docx/NYC_Arrest_Hotspot_Final_Project_Revised.docx`

**Interfaces:**
- Produces: test, lint, render, structure, and accessibility evidence for final delivery.

- [ ] **Step 1: Run the complete automated test suite**

Run: `.venv/bin/python -m pytest -q`

Expected: all tests pass.

- [ ] **Step 2: Run Ruff**

Run: `.venv/bin/python -m ruff check .`

Expected: no violations.

- [ ] **Step 3: Render the DOCX with the canonical document renderer**

Run:

```bash
/Users/sunnyyueh/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
  /Users/sunnyyueh/.codex/plugins/cache/openai-primary-runtime/documents/26.1118.11504/skills/documents/render_docx.py \
  output/docx/NYC_Arrest_Hotspot_Final_Project_Revised.docx \
  --output_dir tmp/docx_revised_render
```

Expected: one PNG per page with no conversion errors.

- [ ] **Step 4: Inspect every page image**

Use the image viewer on every rendered page. Check for clipped tables, split captions, unreadable figures, blank pages, orphan headings, inconsistent fonts, and title-page or footer errors. Rebuild and rerender after any change.

- [ ] **Step 5: Run DOCX structure and accessibility audits**

Use python-docx/XML checks to confirm page numbering fields, at least six native equations, all expected tables and figures, document metadata, and non-empty figure descriptions.

- [ ] **Step 6: Verify git state and final artifact**

Run: `git status --short && git log -5 --oneline && ls -lh output/docx/NYC_Arrest_Hotspot_Final_Project_Revised.docx`

Expected: clean working tree and a non-empty revised DOCX.
