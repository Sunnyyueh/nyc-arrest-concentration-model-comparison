# Final Project Presentation Study Guide PDF Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify one 12-15 page Chinese-first PDF study guide that explains the project, compares every model, and provides English oral-defense answers.

**Architecture:** A single ReportLab builder will define the document theme, reusable flowables, content sections, tables, and selected existing figures. A focused pytest module will run the builder into a temporary directory and verify the PDF structure, required text, page range, and embedded images. The final workflow will render every page with Poppler and visually inspect the PNGs before copying the verified PDF to the main project output directory.

**Tech Stack:** Python 3.12, ReportLab, pypdf, pdfplumber, Pillow, Poppler `pdftoppm`, pytest.

## Global Constraints

- Final file: `output/pdf/NYC_Arrest_Hotspot_Project_Study_Guide.pdf`.
- Target length: 12-15 Letter-size portrait pages.
- Primary language: Traditional Chinese; English is used for model names and answer scripts.
- Use an embedded Chinese-capable TrueType font and verify representative Chinese extraction and rendering.
- Use only the existing verified project numbers and figures from `artifacts/`, `report/final_report.md`, and `presentation/model_focused_final_project.md`.
- Reuse only figures that improve understanding: Gi* map, model RMSE comparison, fold stability, and prediction/residual diagnostics.
- Use ASCII hyphens in generated copy.
- Do not describe arrest records as unbiased crime measurements or interpret predictive coefficients causally.

---

### Task 1: Add a testable study-guide PDF builder

**Files:**
- Create: `scripts/build_study_guide_pdf.py`
- Create: `tests/test_study_guide_pdf.py`

**Interfaces:**
- Consumes: project root path and existing `artifacts/figures/*.png` files.
- Produces: `build_pdf(output_path: Path) -> Path` and a command-line `main()` that writes the stable output filename.

- [ ] **Step 1: Write the failing PDF contract test**

```python
from pathlib import Path

from pypdf import PdfReader

from scripts.build_study_guide_pdf import build_pdf


def test_build_pdf_contains_required_sections(tmp_path: Path) -> None:
    output = build_pdf(tmp_path / "guide.pdf")
    reader = PdfReader(output)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)

    assert 12 <= len(reader.pages) <= 15
    assert "研究問題與完整流程" in text
    assert "Ridge、Lasso 與 Elastic Net" in text
    assert "老師可能追問的問題" in text
    assert "Forward-BIC and Elastic Net are practically tied" in text
    assert output.stat().st_size > 500_000
```

- [ ] **Step 2: Run the focused test and confirm it fails because the builder does not exist**

Run: `PYTHONPATH=src:. .venv/bin/pytest tests/test_study_guide_pdf.py -q`

Expected: collection failure for `scripts.build_study_guide_pdf`.

- [ ] **Step 3: Implement font discovery and reusable document components**

Implement these concrete helpers in `scripts/build_study_guide_pdf.py`:

```python
def find_cjk_font() -> Path: ...
def register_fonts() -> dict[str, str]: ...
def make_styles(fonts: dict[str, str]) -> dict[str, ParagraphStyle]: ...
def section_banner(number: str, title: str, styles: dict[str, ParagraphStyle]) -> Table: ...
def callout(title: str, body: str, styles: dict[str, ParagraphStyle], color: HexColor) -> Table: ...
def scaled_image(path: Path, max_width: float, max_height: float) -> Image: ...
def footer(canvas: Canvas, document: BaseDocTemplate) -> None: ...
```

Use navy `#173A5E`, blue `#2A88B7`, orange `#F28C00`, pale blue `#EAF4F8`, and light gray `#F3F5F7`. Register the discovered CJK font for body text and use a compatible bold face when available.

- [ ] **Step 4: Implement all study-guide sections**

`build_pdf()` must add these sections in order:

1. Cover and one-page project summary.
2. Research question, unit of analysis, X, and y.
3. Data sources and Gi* target construction.
4. Preprocessing and nested NTA-grouped validation.
5. Mean Baseline, Full OLS, and Forward-BIC.
6. Ridge, Lasso, and Elastic Net.
7. PCR and model-difference reference table.
8. Metrics and actual regression results.
9. Coefficient stability and feature selection.
10. Prediction errors and residual map interpretation.
11. Secondary Balanced Logistic Regression.
12. Oral-defense questions with Chinese explanations and English answers.
13. Thirty-second and ninety-second English scripts.
14. Final seven-sentence review sheet and claims to avoid.

Use explicit `PageBreak()` objects to keep the guide within 12-15 pages. Insert the four existing explanatory figures with captions that state what the reader should notice.

- [ ] **Step 5: Run the focused test and confirm it passes**

Run: `PYTHONPATH=src:. .venv/bin/pytest tests/test_study_guide_pdf.py -q`

Expected: `1 passed`.

- [ ] **Step 6: Commit the builder and contract test**

```bash
git add scripts/build_study_guide_pdf.py tests/test_study_guide_pdf.py
git commit -m "feat: add oral-defense study guide PDF builder"
```

### Task 2: Generate and structurally validate the final PDF

**Files:**
- Create: `output/pdf/NYC_Arrest_Hotspot_Project_Study_Guide.pdf`
- Create temporarily: `tmp/pdfs/study-guide-render/`

**Interfaces:**
- Consumes: `build_pdf(output_path)` from Task 1.
- Produces: final PDF and rendered page PNGs used for inspection.

- [ ] **Step 1: Generate the final PDF**

Run: `PYTHONPATH=src:. .venv/bin/python scripts/build_study_guide_pdf.py`

Expected: prints the absolute output path and page count between 12 and 15.

- [ ] **Step 2: Verify structure and text extraction**

Run a Python verification that asserts:

```python
reader = PdfReader(final_path)
assert 12 <= len(reader.pages) <= 15
assert reader.metadata is not None
assert "研究問題與完整流程" in extracted_text
assert "老師可能追問的問題" in extracted_text
assert "Forward-BIC and Elastic Net are practically tied" in extracted_text
assert len(reader.attachments) == 0
```

Also use `pdfplumber` to confirm every page has non-empty extracted text and the file contains no replacement glyph `�`.

- [ ] **Step 3: Render every page with Poppler**

Run:

```bash
mkdir -p tmp/pdfs/study-guide-render
pdftoppm -png -r 130 output/pdf/NYC_Arrest_Hotspot_Project_Study_Guide.pdf tmp/pdfs/study-guide-render/page
```

Expected: 12-15 sequential PNG files.

- [ ] **Step 4: Create a contact sheet for whole-document review**

Use Pillow to place four page thumbnails per row on a white canvas and save `tmp/pdfs/study-guide-contact-sheet.png`.

- [ ] **Step 5: Inspect the contact sheet and every full-size page**

Check for missing Chinese glyphs, black squares, clipped text, table overflow, orphan headings, inconsistent margins, low-resolution figures, or unreadably small English answer scripts. If any defect appears, update the builder, regenerate the PDF, rerun the focused test, render again, and reinspect all pages.

- [ ] **Step 6: Run the full project test suite and formatting checks**

Run:

```bash
PYTHONPATH=src:. .venv/bin/pytest -q
.venv/bin/ruff check .
git diff --check
```

Expected: all tests pass, Ruff reports no errors, and `git diff --check` prints nothing.

- [ ] **Step 7: Commit the verified PDF**

```bash
git add output/pdf/NYC_Arrest_Hotspot_Project_Study_Guide.pdf scripts/build_study_guide_pdf.py tests/test_study_guide_pdf.py
git commit -m "docs: add final project presentation study guide"
```

### Task 3: Copy and verify the user-facing deliverable

**Files:**
- Create: `/Users/sunnyyueh/Documents/Monroe ML Project/output/pdf/NYC_Arrest_Hotspot_Project_Study_Guide.pdf`

**Interfaces:**
- Consumes: the verified worktree PDF from Task 2.
- Produces: the final user-facing PDF in the main project directory.

- [ ] **Step 1: Copy the verified PDF to the main project output folder**

Create the destination folder if needed, then copy the final artifact without changing its contents.

- [ ] **Step 2: Verify the copied file**

Use Python `hashlib.sha256` to confirm the worktree and main-project copies match. Reopen the copied PDF with `PdfReader`, require the same page count, and run `ZipFile`-independent PDF parsing without errors.

- [ ] **Step 3: Confirm a clean worktree**

Run: `git status --short`

Expected: no uncommitted project changes.

