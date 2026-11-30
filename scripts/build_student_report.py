from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

try:
    from scripts.build_docx import FEATURE_LABELS, add_native_equation
except ModuleNotFoundError:
    from build_docx import FEATURE_LABELS, add_native_equation


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "report" / "final_report_student_style.md"
DEFAULT_OUTPUT = ROOT / "output" / "docx" / "NYC_Arrest_Hotspot_Final_Project_Student_Style.docx"

FONT = "Times New Roman"
NAVY = "1F4E79"
LIGHT_BLUE = "DDEBF7"
LIGHT_GRAY = "F2F2F2"
BORDER_GRAY = "BFBFBF"
TEXT_GRAY = RGBColor(89, 89, 89)


def set_run_font(run, size: float | None = None) -> None:
    run.font.name = FONT
    fonts = run._element.get_or_add_rPr().rFonts
    fonts.set(qn("w:ascii"), FONT)
    fonts.set(qn("w:hAnsi"), FONT)
    fonts.set(qn("w:eastAsia"), FONT)
    if size is not None:
        run.font.size = Pt(size)


def configure_document(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = FONT
    normal._element.rPr.rFonts.set(qn("w:ascii"), FONT)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(6)

    title = styles["Title"]
    title.font.name = FONT
    title._element.rPr.rFonts.set(qn("w:ascii"), FONT)
    title._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    title.font.size = Pt(19)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title.paragraph_format.space_after = Pt(12)
    title_border = title._element.get_or_add_pPr().find(qn("w:pBdr"))
    if title_border is not None:
        title._element.get_or_add_pPr().remove(title_border)

    subtitle = styles["Subtitle"]
    subtitle.font.name = FONT
    subtitle._element.rPr.rFonts.set(qn("w:ascii"), FONT)
    subtitle._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    subtitle.font.size = Pt(13)
    subtitle.font.italic = False
    subtitle.font.color.rgb = RGBColor(0, 0, 0)
    subtitle.paragraph_format.space_after = Pt(24)

    for style_name, size in (("Heading 1", 15), ("Heading 2", 13)):
        style = styles[style_name]
        style.font.name = FONT
        style._element.rPr.rFonts.set(qn("w:ascii"), FONT)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(12 if style_name == "Heading 1" else 9)
        style.paragraph_format.space_after = Pt(6)

    caption = styles["Caption"]
    caption.font.name = FONT
    caption._element.rPr.rFonts.set(qn("w:ascii"), FONT)
    caption._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    caption.font.size = Pt(9)
    caption.font.italic = True
    caption.font.color.rgb = TEXT_GRAY
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(8)


def add_footer(section) -> None:
    paragraph = section.footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_after = Pt(0)
    label = paragraph.add_run("CS655 Final Project")
    set_run_font(label, 9)
    label.font.color.rgb = TEXT_GRAY

    tab = OxmlElement("w:ptab")
    tab.set(qn("w:alignment"), "right")
    tab.set(qn("w:relativeTo"), "margin")
    tab.set(qn("w:leader"), "none")
    paragraph.add_run()._r.append(tab)

    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)


def add_hyperlink(paragraph, text: str, url: str) -> None:
    relationship = paragraph.part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), FONT)
    fonts.set(qn("w:hAnsi"), FONT)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    properties.extend([fonts, color, underline])
    value = OxmlElement("w:t")
    value.text = text
    run.extend([properties, value])
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


TOKEN_PATTERN = re.compile(r"(\*\*.+?\*\*|`.+?`|https://[^\s]+)")


def add_rich_text(paragraph, text: str) -> None:
    cursor = 0
    for match in TOKEN_PATTERN.finditer(text):
        if match.start() > cursor:
            set_run_font(paragraph.add_run(text[cursor : match.start()]))
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
            set_run_font(run)
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, 11)
        else:
            trailing = ""
            while token and token[-1] in ".,;:)":
                trailing = token[-1] + trailing
                token = token[:-1]
            add_hyperlink(paragraph, token, token)
            if trailing:
                set_run_font(paragraph.add_run(trailing))
        cursor = match.end()
    if cursor < len(text):
        set_run_font(paragraph.add_run(text[cursor:]))


def set_cell_shading(cell, fill: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = properties.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        properties.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_margins(cell, value: int = 90) -> None:
    properties = cell._tc.get_or_add_tcPr()
    margins = properties.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        properties.append(margins)
    for name in ("top", "start", "bottom", "end"):
        margin = margins.find(qn(f"w:{name}"))
        if margin is None:
            margin = OxmlElement(f"w:{name}")
            margins.append(margin)
        margin.set(qn("w:w"), str(value))
        margin.set(qn("w:type"), "dxa")


def set_table_borders(table) -> None:
    properties = table._tbl.tblPr
    borders = properties.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        properties.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = borders.find(qn(f"w:{edge}"))
        if element is None:
            element = OxmlElement(f"w:{edge}")
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), BORDER_GRAY)


def add_table(
    document: Document,
    rows: list[list[str]],
    widths: list[float],
    caption: str,
) -> None:
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    for column_index, width in enumerate(widths):
        for cell in table.columns[column_index].cells:
            cell.width = Inches(width)

    for row_index, values in enumerate(rows):
        if row_index == 0:
            properties = table.rows[0]._tr.get_or_add_trPr()
            header = OxmlElement("w:tblHeader")
            header.set(qn("w:val"), "true")
            properties.append(header)
        for column_index, value in enumerate(values):
            cell = table.cell(row_index, column_index)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            set_cell_shading(
                cell,
                NAVY if row_index == 0 else (LIGHT_BLUE if row_index % 2 == 0 else "FFFFFF"),
            )
            paragraph = cell.paragraphs[0]
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if column_index == 0 else WD_ALIGN_PARAGRAPH.CENTER
            )
            paragraph.paragraph_format.space_after = Pt(0)
            run = paragraph.add_run(str(value))
            set_run_font(run, 9)
            if row_index == 0:
                run.bold = True
                run.font.color.rgb = RGBColor(255, 255, 255)

    caption_paragraph = document.add_paragraph(style="Caption")
    add_rich_text(caption_paragraph, caption)


def add_named_table(document: Document, name: str) -> None:
    table_dir = ROOT / "artifacts" / "tables"
    if name == "model_roles":
        rows = [
            ["Model", "Main idea", "Reason for inclusion"],
            ["Mean baseline", "Predict the training mean", "Shows whether ACS predictors help"],
            ["Full OLS", "Keep all 13 predictors", "Direct coefficient reference"],
            ["Forward-BIC", "Select a small OLS model", "Tests whether a simple model is enough"],
            ["Ridge", "Shrink every coefficient", "Handles overlapping predictors"],
            [
                "Lasso",
                "Shrink and set some coefficients to zero",
                "Combines prediction and selection",
            ],
            ["Elastic Net", "Combine L1 and L2 penalties", "Adds stability while remaining sparse"],
            ["PCR", "Regress on principal components", "Alternative treatment of collinearity"],
        ]
        add_table(
            document,
            rows,
            [1.25, 2.2, 3.05],
            "Table 1. Purpose of each regression model in the comparison.",
        )
    elif name == "data_audit":
        audit = json.loads((table_dir / "data_audit.json").read_text(encoding="utf-8"))
        rows = [
            ["Item", "Result"],
            ["Valid 2025 arrest points", f"{audit['valid_arrests_loaded']:,}"],
            ["Assigned to a tract", f"{audit['assigned_arrests']:,}"],
            ["Assignment rate", f"{audit['assignment_rate']:.3%}"],
            ["Tracts used to build Gi*", f"{audit['census_tracts']:,}"],
            ["Populated modeling tracts", f"{audit['modeling_tracts']:,}"],
            ["ACS predictors", "13"],
            ["NTA groups", "214"],
            ["Gi* hotspot tracts", f"{audit['hotspot_tracts']:,}"],
        ]
        add_table(
            document,
            rows,
            [4.6, 1.6],
            "Table 2. Data and merge summary.",
        )
    elif name == "model_training":
        rows = [
            ["Model", "Training objective", "Tuning and selected setting"],
            ["Mean baseline", "Predict the outer-training mean", "No tuning"],
            ["Full OLS", "Minimize RSS with all 13 predictors", "No tuning"],
            [
                "Forward-BIC OLS",
                "Add variables while BIC decreases; then fit OLS",
                "Selection repeated in every outer fold",
            ],
            [
                "Ridge",
                "Minimize RSS with an L2 penalty",
                "α: 0.1, 1, 10, 100; selected 100 in all folds",
            ],
            [
                "Lasso",
                "Minimize RSS with an L1 penalty",
                "α: .001, .01, .05, .1; selected .01 or .05",
            ],
            [
                "Elastic Net",
                "Minimize RSS with mixed L1 and L2 penalties",
                "α: .001-.1; ρ: .25, .50, .75; selected α=.05",
            ],
            [
                "PCR",
                "Apply PCA, then minimize OLS RSS",
                "K: 4, 6, 8, 10, 12; selected 4 in four folds",
            ],
        ]
        add_table(
            document,
            rows,
            [1.25, 2.55, 2.7],
            "Table 3. Training objectives, tuning choices, and observed outer-fold settings.",
        )
    elif name == "regression":
        frame = pd.read_csv(table_dir / "regression_metrics.csv")
        rows = [["Model", "RMSE", "Fold SD", "MAE", "R²", "Complexity"]]
        rows.extend(
            [
                row.model,
                f"{row.rmse:.5f}",
                f"{row.rmse_sd:.3f}",
                f"{row.mae:.3f}",
                f"{row.r2:.3f}",
                row.complexity,
            ]
            for row in frame.itertuples()
        )
        add_table(
            document,
            rows,
            [1.45, 0.78, 0.75, 0.7, 0.62, 1.7],
            "Table 4. NTA-grouped out-of-fold regression results. Lower RMSE and MAE are better.",
        )
    elif name == "coefficient_comparison":
        frame = pd.read_csv(table_dir / "coefficient_focus.csv")
        models = ["Full OLS", "Forward-BIC OLS", "Ridge", "Lasso", "Elastic Net"]
        rows = [["Predictor", *models]]
        rows.extend(
            [
                FEATURE_LABELS.get(row["feature"], row["feature"]),
                *(f"{row[model]:.3f}" for model in models),
            ]
            for _, row in frame.iterrows()
        )
        add_table(
            document,
            rows,
            [1.55, 0.82, 1.05, 0.72, 0.72, 0.92],
            "Table 5. Selected standardized coefficients from descriptive full-data fits.",
        )
    elif name == "classification":
        row = pd.read_csv(table_dir / "classification_metrics.csv").iloc[0]
        rows = [
            ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1", "False positives"],
            [
                f"{row.roc_auc:.3f}",
                f"{row.pr_auc:.3f}",
                f"{row.precision:.3f}",
                f"{row.recall:.3f}",
                f"{row.f1:.3f}",
                "533",
            ],
        ]
        add_table(
            document,
            rows,
            [1.05, 1.0, 1.0, 0.9, 0.8, 1.35],
            "Table 6. Secondary hotspot classification results at a 0.5 threshold.",
        )
    else:
        raise ValueError(f"Unknown table marker: {name}")


def add_figure(document: Document, marker: str) -> None:
    match = re.fullmatch(r"\[\[FIGURE:([^|]+)\|(.+)\]\]", marker)
    if not match:
        raise ValueError(f"Invalid figure marker: {marker}")
    filename, caption = match.groups()
    path = ROOT / "artifacts" / "figures" / filename
    if not path.exists():
        raise FileNotFoundError(path)

    width = 6.25
    if "map" in filename:
        width = 5.55
    if "scatter" in filename:
        width = 5.2

    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(5)
    paragraph.paragraph_format.space_after = Pt(1)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run()
    shape = run.add_picture(str(path), width=Inches(width))
    shape._inline.docPr.set("title", filename)
    shape._inline.docPr.set("descr", caption)

    caption_paragraph = document.add_paragraph(style="Caption")
    add_rich_text(caption_paragraph, caption)


def add_figure_pair(document: Document, marker: str) -> None:
    match = re.fullmatch(r"\[\[FIGURE_PAIR:([^|]+)\|(.+)\|\|([^|]+)\|(.+)\]\]", marker)
    if not match:
        raise ValueError(f"Invalid figure-pair marker: {marker}")
    filename_a, caption_a, filename_b, caption_b = match.groups()
    paths = [
        ROOT / "artifacts" / "figures" / filename_a,
        ROOT / "artifacts" / "figures" / filename_b,
    ]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)

    table = document.add_table(rows=2, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    properties = table._tbl.tblPr
    borders = properties.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        properties.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "nil")
        borders.append(element)

    for column, (path, caption) in enumerate(zip(paths, (caption_a, caption_b), strict=True)):
        for row in table.rows:
            row.cells[column].width = Inches(3.15)
            set_cell_margins(row.cells[column], 45)
        image_paragraph = table.cell(0, column).paragraphs[0]
        image_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        image_paragraph.paragraph_format.space_after = Pt(0)
        run = image_paragraph.add_run()
        shape = run.add_picture(str(path), width=Inches(3.0))
        shape._inline.docPr.set("title", path.name)
        shape._inline.docPr.set("descr", caption)

        caption_paragraph = table.cell(1, column).paragraphs[0]
        caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption_paragraph.paragraph_format.space_after = Pt(6)
        caption_run = caption_paragraph.add_run(caption)
        set_run_font(caption_run, 8.5)
        caption_run.italic = True
        caption_run.font.color.rgb = TEXT_GRAY


def add_title_page(document: Document) -> None:
    title = document.add_paragraph(
        "Predicting Spatial Concentrations of 2025 Arrests in New York City",
        style="Title",
    )
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = document.add_paragraph(
        "A Comparison of Regression Models Using Census Tract Characteristics",
        style="Subtitle",
    )
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

    document.add_paragraph("")
    for line in ("Sunny Yueh", "CS655 Final Project", "November 2026"):
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(4)
        run = paragraph.add_run(line)
        set_run_font(run, 12)

    document.add_paragraph("")
    summary = document.add_paragraph()
    summary.alignment = WD_ALIGN_PARAGRAPH.CENTER
    summary.paragraph_format.space_before = Pt(24)
    summary.paragraph_format.left_indent = Inches(0.6)
    summary.paragraph_format.right_indent = Inches(0.6)
    run = summary.add_run(
        "2025 NYPD arrests, 2020-2024 ACS tract characteristics, nested NTA-grouped validation, and model comparison"
    )
    set_run_font(run, 11)
    run.font.color.rgb = TEXT_GRAY
    document.add_page_break()


def parse_report(document: Document, source: Path) -> None:
    lines = source.read_text(encoding="utf-8").splitlines()
    first_break = lines.index("[[PAGEBREAK]]")
    lines = lines[first_break + 1 :]
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        if not paragraph_lines:
            return
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.line_spacing = 1.1
        paragraph.paragraph_format.space_after = Pt(6)
        add_rich_text(paragraph, " ".join(paragraph_lines))
        paragraph_lines.clear()

    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            flush_paragraph()
        elif line == "[[PAGEBREAK]]":
            flush_paragraph()
            document.add_page_break()
        elif line.startswith("## "):
            flush_paragraph()
            document.add_heading(line[3:], level=1)
        elif line.startswith("### "):
            flush_paragraph()
            document.add_heading(line[4:], level=2)
        elif line.startswith("> "):
            flush_paragraph()
            equation = re.sub(r"^Equation \d+\.\s*", "", line[2:])
            add_native_equation(document, equation)
        elif line.startswith("[[TABLE:"):
            flush_paragraph()
            name = line.removeprefix("[[TABLE:").removesuffix("]]")
            add_named_table(document, name)
        elif line.startswith("[[FIGURE_PAIR:"):
            flush_paragraph()
            add_figure_pair(document, line)
        elif line.startswith("[[FIGURE:"):
            flush_paragraph()
            add_figure(document, line)
        elif line.startswith("- "):
            flush_paragraph()
            while index < len(lines) and lines[index].strip().startswith("- "):
                paragraph = document.add_paragraph(style="List Bullet")
                paragraph.paragraph_format.space_after = Pt(3)
                add_rich_text(paragraph, lines[index].strip()[2:])
                index += 1
            continue
        else:
            paragraph_lines.append(line)
        index += 1
    flush_paragraph()


def build_student_report(
    source: Path = DEFAULT_SOURCE,
    output: Path = DEFAULT_OUTPUT,
) -> Path:
    source = Path(source)
    output = Path(output)
    document = Document()
    configure_document(document)
    add_footer(document.sections[0])
    document.core_properties.title = (
        "Predicting Spatial Concentrations of 2025 Arrests in New York City"
    )
    document.core_properties.author = "Sunny Yueh"
    document.core_properties.subject = "CS655 Final Project"
    add_title_page(document)
    parse_report(document, source)

    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)
    print(f"Created {output.resolve()}")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the student-style CS655 final report.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_student_report(args.source, args.output)


if __name__ == "__main__":
    main()
