#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
NAVY = "17324D"
LIGHT_BLUE = "EAF3F7"
LIGHT_GRAY = "F4F5F6"
BORDER_GRAY = "D9D9D9"
TEXT_GRAY = RGBColor(89, 99, 110)
FEATURE_LABELS = {
    "log_total_population": "Log population",
    "median_age_years": "Median age",
    "log_median_household_income_usd": "Log household income",
    "unemployment_rate_pct": "Unemployment",
    "poverty_rate_pct": "Poverty",
    "bachelors_or_higher_pct": "Bachelor's or higher",
    "foreign_born_pct": "Foreign born",
    "public_transit_commute_pct": "Public-transit commute",
    "housing_vacancy_pct": "Housing vacancy",
    "renter_occupied_pct": "Renter occupied",
    "no_vehicle_available_pct": "No vehicle available",
    "log_median_gross_rent_usd": "Log gross rent",
    "gini_index": "Gini index",
}


def set_run_font(run, name: str = "Arial", size: float | None = None) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)


def configure_styles(doc: Document) -> None:
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Arial"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(32, 38, 44)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.08

    title = styles["Title"]
    title.font.name = "Arial"
    title._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    title._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
    title.font.size = Pt(25)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title.paragraph_format.space_after = Pt(14)
    title_properties = title._element.get_or_add_pPr()
    title_border = title_properties.find(qn("w:pBdr"))
    if title_border is not None:
        title_properties.remove(title_border)

    subtitle = styles["Subtitle"]
    subtitle.font.name = "Arial"
    subtitle._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    subtitle._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
    subtitle.font.size = Pt(13)
    subtitle.font.italic = False
    subtitle.font.color.rgb = RGBColor(0, 0, 0)
    subtitle.paragraph_format.space_after = Pt(24)

    for style_name, size in (("Heading 1", 17), ("Heading 2", 12.5)):
        style = styles[style_name]
        style.font.name = "Arial"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(11 if style_name == "Heading 1" else 8)
        style.paragraph_format.space_after = Pt(5)

    caption = styles["Caption"]
    caption.font.name = "Arial"
    caption._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    caption._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
    caption.font.size = Pt(8.5)
    caption.font.italic = True
    caption.font.color.rgb = TEXT_GRAY
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(8)
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER


def configure_page(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.62)
    section.left_margin = Inches(0.78)
    section.right_margin = Inches(0.78)


def add_page_number(section) -> None:
    paragraph = section.footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    set_run_font(run, size=8)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    display = OxmlElement("w:t")
    display.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instruction, separate, display, end])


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
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), "Arial")
    fonts.set(qn("w:hAnsi"), "Arial")
    properties.extend([fonts, color, underline])
    text_element = OxmlElement("w:t")
    text_element.text = text
    run.extend([properties, text_element])
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


TOKEN_PATTERN = re.compile(r"(\*\*.+?\*\*|`.+?`|https://[^\s]+)")


def add_rich_text(paragraph, text: str) -> None:
    cursor = 0
    for match in TOKEN_PATTERN.finditer(text):
        if match.start() > cursor:
            run = paragraph.add_run(text[cursor : match.start()])
            set_run_font(run)
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
            set_run_font(run)
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, "Courier New", 9.5)
        else:
            trailing = ""
            while token and token[-1] in ".,;:)":
                trailing = token[-1] + trailing
                token = token[:-1]
            add_hyperlink(paragraph, token, token)
            if trailing:
                run = paragraph.add_run(trailing)
                set_run_font(run)
        cursor = match.end()
    if cursor < len(text):
        run = paragraph.add_run(text[cursor:])
        set_run_font(run)


def set_cell_shading(cell, fill: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = properties.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        properties.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_margins(
    cell, top: int = 90, start: int = 100, bottom: int = 90, end: int = 100
) -> None:
    properties = cell._tc.get_or_add_tcPr()
    margins = properties.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        properties.append(margins)
    for margin_name, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        margin = margins.find(qn(f"w:{margin_name}"))
        if margin is None:
            margin = OxmlElement(f"w:{margin_name}")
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


def mark_header_row(row) -> None:
    properties = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    properties.append(header)


def add_table(doc: Document, rows: list[list[str]], widths: list[float], caption: str) -> None:
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    for column_index, width in enumerate(widths):
        for cell in table.columns[column_index].cells:
            cell.width = Inches(width)
    for row_index, values in enumerate(rows):
        for column_index, value in enumerate(values):
            cell = table.cell(row_index, column_index)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            if row_index == 0:
                set_cell_shading(cell, NAVY)
            elif row_index % 2 == 0:
                set_cell_shading(cell, LIGHT_BLUE)
            else:
                set_cell_shading(cell, "FFFFFF")
            paragraph = cell.paragraphs[0]
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if column_index == 0 else WD_ALIGN_PARAGRAPH.CENTER
            )
            paragraph.paragraph_format.space_after = Pt(0)
            run = paragraph.add_run(str(value))
            set_run_font(run, size=8.5)
            if row_index == 0:
                run.bold = True
                run.font.color.rgb = RGBColor(255, 255, 255)
    mark_header_row(table.rows[0])
    paragraph = doc.add_paragraph(style="Caption")
    add_rich_text(paragraph, caption)


def math_run(text: str, *, normal: bool = False) -> OxmlElement:
    run = OxmlElement("m:r")
    if normal:
        properties = OxmlElement("m:rPr")
        properties.append(OxmlElement("m:nor"))
        run.append(properties)
    value = OxmlElement("m:t")
    value.text = text
    run.append(value)
    return run


def append_math(parent: OxmlElement, parts: list[OxmlElement]) -> None:
    for part in parts:
        parent.append(part)


def math_script(
    kind: str,
    base: list[OxmlElement],
    script: list[OxmlElement],
) -> OxmlElement:
    element = OxmlElement(f"m:{kind}")
    base_element = OxmlElement("m:e")
    append_math(base_element, base)
    script_element = OxmlElement("m:sub" if kind == "sSub" else "m:sup")
    append_math(script_element, script)
    element.extend([base_element, script_element])
    return element


def math_subsup(
    base: list[OxmlElement],
    subscript: list[OxmlElement],
    superscript: list[OxmlElement],
) -> OxmlElement:
    element = OxmlElement("m:sSubSup")
    for name, parts in (
        ("m:e", base),
        ("m:sub", subscript),
        ("m:sup", superscript),
    ):
        child = OxmlElement(name)
        append_math(child, parts)
        element.append(child)
    return element


def math_fraction(
    numerator: list[OxmlElement],
    denominator: list[OxmlElement],
) -> OxmlElement:
    element = OxmlElement("m:f")
    for name, parts in (("m:num", numerator), ("m:den", denominator)):
        child = OxmlElement(name)
        append_math(child, parts)
        element.append(child)
    return element


def math_accent(base: list[OxmlElement], accent: str) -> OxmlElement:
    element = OxmlElement("m:acc")
    properties = OxmlElement("m:accPr")
    character = OxmlElement("m:chr")
    character.set(qn("m:val"), accent)
    properties.append(character)
    base_element = OxmlElement("m:e")
    append_math(base_element, base)
    element.extend([properties, base_element])
    return element


def equation_parts(source: str) -> list[OxmlElement]:
    sub = lambda base, script: math_script("sSub", base, script)
    sup = lambda base, script: math_script("sSup", base, script)

    if source.startswith("Gi*_i"):
        weighted_sum = [
            math_run("["),
            sub([math_run("Σ")], [math_run("j")]),
            math_run(" "),
            sub([math_run("w")], [math_run("ij")]),
            math_run(" "),
            sub([math_run("c")], [math_run("j")]),
            math_run(" − "),
            math_accent([math_run("x")], "¯"),
            math_run(" "),
            sub([math_run("Σ")], [math_run("j")]),
            math_run(" "),
            sub([math_run("w")], [math_run("ij")]),
            math_run("]"),
        ]
        standardization = [
            math_run("[S × "),
            math_run("weight standardization", normal=True),
            math_run("]"),
        ]
        return [
            math_subsup([math_run("G")], [math_run("i")], [math_run("*")]),
            math_run(" = "),
            math_fraction(weighted_sum, standardization),
        ]

    if source.startswith("β_hat_OLS"):
        residual = [
            math_run("["),
            sub([math_run("y")], [math_run("i")]),
            math_run(" − ("),
            sub([math_run("β")], [math_run("0")]),
            math_run(" + "),
            math_subsup([math_run("x")], [math_run("i")], [math_run("T")]),
            math_run("β)]"),
        ]
        return [
            sub([math_accent([math_run("β")], "^")], [math_run("OLS")]),
            math_run(" = "),
            math_run("arg ", normal=True),
            sub([math_run("min", normal=True)], [math_run("β")]),
            math_run(" "),
            sub([math_run("Σ")], [math_run("i")]),
            math_run(" "),
            sup(residual, [math_run("2")]),
        ]

    if source.startswith("BIC ="):
        return [
            math_run("BIC", normal=True),
            math_run(" = n "),
            math_run("ln", normal=True),
            math_run("(RSS/n) + k "),
            math_run("ln", normal=True),
            math_run("(n)"),
        ]

    if source.startswith("Z_K ="):
        return [
            sub([math_run("Z")], [math_run("K")]),
            math_run(" = X"),
            sub([math_run("W")], [math_run("K")]),
            math_run(",    y = "),
            sub([math_run("β")], [math_run("0")]),
            math_run(" + "),
            sub([math_run("Z")], [math_run("K")]),
            math_run("γ + ε"),
        ]

    objective = [
        math_run("arg ", normal=True),
        sub([math_run("min", normal=True)], [math_run("β")]),
        math_run(" ["),
        math_run("RSS", normal=True),
        math_run(" + α"),
    ]
    if source == "arg min_β [RSS + α Σ_j β_j²].":
        penalty = [
            sub([math_run("Σ")], [math_run("j")]),
            math_subsup([math_run("β")], [math_run("j")], [math_run("2")]),
        ]
        return objective + penalty + [math_run("]")]
    if source == "arg min_β [RSS + α Σ_j |β_j|].":
        penalty = [
            sub([math_run("Σ")], [math_run("j")]),
            math_run("|"),
            sub([math_run("β")], [math_run("j")]),
            math_run("|"),
        ]
        return objective + penalty + [math_run("]")]
    if source.startswith("arg min_β [RSS + α {ρ"):
        lasso = [
            math_run("ρ"),
            sub([math_run("Σ")], [math_run("j")]),
            math_run("|"),
            sub([math_run("β")], [math_run("j")]),
            math_run("|"),
        ]
        ridge = [
            math_fraction([math_run("1−ρ")], [math_run("2")]),
            sub([math_run("Σ")], [math_run("j")]),
            math_subsup([math_run("β")], [math_run("j")], [math_run("2")]),
        ]
        return objective + [math_run("{")] + lasso + [math_run(" + ")] + ridge + [math_run("}")]
    if source.startswith("log[p_i"):
        numerator = [sub([math_run("p")], [math_run("i")])]
        denominator = [
            math_run("1−"),
            sub([math_run("p")], [math_run("i")]),
        ]
        return [
            math_run("log", normal=True),
            math_run("["),
            math_fraction(numerator, denominator),
            math_run("] = "),
            sub([math_run("β")], [math_run("0")]),
            math_run(" + "),
            math_subsup([math_run("x")], [math_run("i")], [math_run("T")]),
            math_run("β"),
        ]
    raise ValueError(f"Unsupported equation: {source}")


def add_native_equation(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.paragraph_format.keep_together = True
    math_paragraph = OxmlElement("m:oMathPara")
    math = OxmlElement("m:oMath")
    append_math(math, equation_parts(text))
    math_paragraph.append(math)
    paragraph._p.append(math_paragraph)


def add_figure(doc: Document, marker: str) -> None:
    match = re.fullmatch(r"\[\[FIGURE:([^|]+)\|(.+)\]\]", marker)
    if not match:
        raise ValueError(f"Invalid figure marker: {marker}")
    filename, caption = match.groups()
    path = ROOT / "artifacts" / "figures" / filename
    width = 5.75 if "map" in filename else 6.3
    if filename == "arrest_count_map.png":
        width = 4.6
    if "scatter" in filename:
        width = 5.4
    if "coefficient_paths" in filename:
        width = 6.5
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(5)
    paragraph.paragraph_format.space_after = Pt(1)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run()
    shape = run.add_picture(str(path), width=Inches(width))
    shape._inline.docPr.set("title", filename)
    shape._inline.docPr.set("descr", caption)
    caption_paragraph = doc.add_paragraph(style="Caption")
    add_rich_text(caption_paragraph, caption)


def add_named_table(doc: Document, name: str) -> None:
    table_dir = ROOT / "artifacts" / "tables"
    if name == "data_audit":
        audit = json.loads((table_dir / "data_audit.json").read_text(encoding="utf-8"))
        rows = [
            ["Audit item", "Result"],
            ["Valid 2025 arrest records", f"{audit['valid_arrests_loaded']:,}"],
            ["Assigned to a census tract", f"{audit['assigned_arrests']:,}"],
            ["Spatial assignment rate", f"{audit['assignment_rate']:.3%}"],
            ["NYC census tracts", f"{audit['census_tracts']:,}"],
            ["Exact ACS matches", f"{audit['acs_matched_tracts']:,}"],
            ["Supervised modeling tracts", f"{audit['modeling_tracts']:,}"],
            ["Gi* hotspots in modeling cohort", f"{audit['hotspot_tracts']:,}"],
        ]
        add_table(doc, rows, [4.2, 1.55], "Table 1. Data-processing and merge audit.")
    elif name == "regression":
        frame = pd.read_csv(table_dir / "regression_metrics.csv")
        rows = [["Model", "RMSE", "Fold SD", "MAE", "R²", "Complexity"]]
        rows.extend(
            [
                row.model,
                f"{row.rmse:.3f}",
                f"{row.rmse_sd:.3f}",
                f"{row.mae:.3f}",
                f"{row.r2:.3f}",
                row.complexity,
            ]
            for row in frame.itertuples()
        )
        add_table(
            doc,
            rows,
            [1.65, 0.72, 0.72, 0.72, 0.65, 1.25],
            "Table 2. Nested NTA-grouped out-of-fold regression performance. Fold SD is the standard deviation of the five outer-fold RMSE values.",
        )
    elif name == "fold_rmse":
        frame = pd.read_csv(table_dir / "regression_fold_rmse_table.csv")
        rows = [["Model", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5"]]
        rows.extend(
            [
                row.model,
                f"{row.fold_1:.3f}",
                f"{row.fold_2:.3f}",
                f"{row.fold_3:.3f}",
                f"{row.fold_4:.3f}",
                f"{row.fold_5:.3f}",
            ]
            for row in frame.itertuples()
        )
        add_table(
            doc,
            rows,
            [1.75, 0.78, 0.78, 0.78, 0.78, 0.78],
            "Table 3. RMSE in each NTA-grouped outer fold. Lower values indicate smaller prediction error.",
        )
    elif name == "diagnostics":
        frame = pd.read_csv(table_dir / "collinearity_diagnostics.csv").head(6)
        summary = json.loads((table_dir / "diagnostic_summary.json").read_text(encoding="utf-8"))
        rows = [["Diagnostic item", "Value"]]
        rows.extend(
            [FEATURE_LABELS.get(row.feature, row.feature), f"VIF {row.vif:.2f}"]
            for row in frame.itertuples()
        )
        rows.append(["Standardized XᵀX condition number", f"{summary['condition_number']:.2f}"])
        add_table(
            doc,
            rows,
            [4.15, 1.55],
            "Table 4. Collinearity diagnostics. The six largest VIF values are shown.",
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
            doc,
            rows,
            [1.65, 0.78, 1.05, 0.72, 0.72, 0.9],
            "Table 5. Selected standardized coefficients from the full-data descriptive fits. Zero indicates exclusion by a sparse model.",
        )
    elif name == "classification":
        row = pd.read_csv(table_dir / "classification_metrics.csv").iloc[0]
        rows = [
            ["Model", "ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"],
            [
                "Logistic Regression",
                f"{row.roc_auc:.3f}",
                f"{row.pr_auc:.3f}",
                f"{row.precision:.3f}",
                f"{row.recall:.3f}",
                f"{row.f1:.3f}",
            ],
        ]
        add_table(
            doc,
            rows,
            [1.75, 0.9, 0.9, 0.9, 0.8, 0.65],
            "Table 6. Hotspot classification results at a 0.5 probability threshold.",
        )
    else:
        raise ValueError(f"Unknown report table: {name}")


def add_title_page(doc: Document) -> None:
    title = doc.add_paragraph(
        "Explaining and Predicting Spatial Concentrations of Arrests in New York City",
        style="Title",
    )
    title_properties = title._p.get_or_add_pPr()
    title_border = title_properties.find(qn("w:pBdr"))
    if title_border is not None:
        title_properties.remove(title_border)
    doc.add_paragraph(
        "A Comparison of Linear, Regularized, Dimension-Reduction, and Classification Models",
        style="Subtitle",
    )
    doc.add_paragraph("")
    for line in ("Sunny Yueh", "CS655 Final Project", "Nested Model Comparison", "November 2026"):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(2)
        run = paragraph.add_run(line)
        set_run_font(run, size=11)
        run.font.color.rgb = TEXT_GRAY
    doc.add_paragraph("")
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(25)
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run("Study design")
    run.bold = True
    set_run_font(run, size=10.5)
    for line in (
        "2025 NYPD arrests and 2020-2024 ACS tract characteristics",
        "Nested grouped validation, seven regressions, and a secondary classifier",
    ):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(1)
        run = paragraph.add_run(line)
        set_run_font(run, size=10.5)
    doc.add_page_break()


def markdown_to_docx(source: Path, output: Path) -> None:
    document = Document()
    configure_page(document)
    configure_styles(document)
    add_page_number(document.sections[0])
    document.core_properties.title = (
        "Explaining and Predicting Spatial Concentrations of Arrests in New York City"
    )
    document.core_properties.author = "Sunny Yueh"
    document.core_properties.subject = "CS655 Final Project"
    add_title_page(document)

    lines = source.read_text(encoding="utf-8").splitlines()
    first_break = lines.index("[[PAGEBREAK]]")
    lines = lines[first_break + 1 :]
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        if paragraph_lines:
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.space_after = Pt(5)
            paragraph.paragraph_format.line_spacing = 1.08
            add_rich_text(paragraph, " ".join(paragraph_lines))
            paragraph_lines.clear()

    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            flush_paragraph()
            index += 1
            continue
        if line == "[[PAGEBREAK]]":
            flush_paragraph()
            following_heading = next(
                (candidate.strip() for candidate in lines[index + 1 :] if candidate.strip()),
                "",
            )
            if following_heading != "## 4. Methodology":
                document.add_page_break()
        elif line.startswith("## "):
            flush_paragraph()
            heading = document.add_heading(line[3:], level=1)
            heading.paragraph_format.space_before = Pt(11)
            heading.paragraph_format.space_after = Pt(5)
        elif line.startswith("### "):
            flush_paragraph()
            heading = document.add_heading(line[4:], level=2)
            heading.paragraph_format.space_before = Pt(10)
            heading.paragraph_format.space_after = Pt(5)
        elif line.startswith("> "):
            flush_paragraph()
            equation = re.sub(r"^Equation \d+\.\s*", "", line[2:])
            add_native_equation(document, equation)
        elif line.startswith("[[TABLE:"):
            flush_paragraph()
            add_named_table(document, line.removeprefix("[[TABLE:").removesuffix("]]"))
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

    for section in document.sections:
        section.start_type = (
            WD_SECTION.NEW_PAGE if section is not document.sections[0] else section.start_type
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an editable Word version of the report.")
    parser.add_argument("--source", type=Path, default=ROOT / "report" / "final_report.md")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "docx" / "NYC_Arrest_Hotspot_Final_Project_Visual_Results.docx",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    markdown_to_docx(arguments.source, arguments.output)
