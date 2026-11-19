#!/usr/bin/env python3
import argparse
import re
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
FONT_ROOT = Path("/System/Library/Fonts/Supplemental")
NAVY = colors.HexColor("#17324D")
BLUE = colors.HexColor("#2E86AB")
LIGHT_BLUE = colors.HexColor("#EAF3F7")
LIGHT_GRAY = colors.HexColor("#F2F4F5")
MID_GRAY = colors.HexColor("#66717E")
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


def register_fonts() -> None:
    pdfmetrics.registerFont(TTFont("Arial", FONT_ROOT / "Arial.ttf"))
    pdfmetrics.registerFont(TTFont("Arial-Bold", FONT_ROOT / "Arial Bold.ttf"))
    pdfmetrics.registerFont(TTFont("Arial-Italic", FONT_ROOT / "Arial Italic.ttf"))
    pdfmetrics.registerFont(
        TTFont("Arial-BoldItalic", FONT_ROOT / "Arial Bold Italic.ttf")
    )
    pdfmetrics.registerFontFamily(
        "Arial",
        normal="Arial",
        bold="Arial-Bold",
        italic="Arial-Italic",
        boldItalic="Arial-BoldItalic",
    )


def make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ProjectTitle",
            parent=base["Title"],
            fontName="Arial-Bold",
            fontSize=25,
            leading=30,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=16,
        ),
        "subtitle": ParagraphStyle(
            "ProjectSubtitle",
            parent=base["Normal"],
            fontName="Arial",
            fontSize=13,
            leading=18,
            textColor=BLUE,
            spaceAfter=28,
        ),
        "meta": ParagraphStyle(
            "Meta",
            parent=base["Normal"],
            fontName="Arial",
            fontSize=11,
            leading=17,
            textColor=MID_GRAY,
        ),
        "h1": ParagraphStyle(
            "Section",
            parent=base["Heading1"],
            fontName="Arial-Bold",
            fontSize=17,
            leading=21,
            textColor=NAVY,
            spaceBefore=9,
            spaceAfter=10,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "Subsection",
            parent=base["Heading2"],
            fontName="Arial-Bold",
            fontSize=11.7,
            leading=15,
            textColor=BLUE,
            spaceBefore=7,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Arial",
            fontSize=9.25,
            leading=13.0,
            alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#20262C"),
            spaceAfter=6.5,
            allowWidows=0,
            allowOrphans=0,
        ),
        "equation": ParagraphStyle(
            "Equation",
            parent=base["BodyText"],
            fontName="Arial-Italic",
            fontSize=9.0,
            leading=13,
            alignment=TA_CENTER,
            textColor=NAVY,
            backColor=LIGHT_BLUE,
            borderColor=colors.HexColor("#C9DDE7"),
            borderWidth=0.5,
            borderPadding=7,
            spaceBefore=4,
            spaceAfter=9,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["BodyText"],
            fontName="Arial-Italic",
            fontSize=8.1,
            leading=10.5,
            alignment=TA_CENTER,
            textColor=MID_GRAY,
            spaceBefore=4,
            spaceAfter=9,
        ),
        "table": ParagraphStyle(
            "TableCell",
            parent=base["BodyText"],
            fontName="Arial",
            fontSize=7.8,
            leading=9.5,
            alignment=TA_LEFT,
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            parent=base["BodyText"],
            fontName="Arial-Bold",
            fontSize=7.7,
            leading=9.5,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "bullet": ParagraphStyle(
            "BulletBody",
            parent=base["BodyText"],
            fontName="Arial",
            fontSize=9.1,
            leading=12.5,
            textColor=colors.HexColor("#20262C"),
        ),
    }


def inline_markup(text: str) -> str:
    value = escape(text.strip())
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    value = re.sub(r"`(.+?)`", r'<font name="Courier">\1</font>', value)
    value = re.sub(
        r"(https://[^\s<]+)",
        r'<link href="\1" color="#2E86AB">\1</link>',
        value,
    )
    return value


def make_table(
    rows: list[list[str]],
    styles: dict[str, ParagraphStyle],
    widths: list[float] | None = None,
) -> Table:
    formatted = []
    for row_index, row in enumerate(rows):
        style = styles["table_header"] if row_index == 0 else styles["table"]
        formatted.append([Paragraph(inline_markup(str(value)), style) for value in row])
    table = Table(formatted, colWidths=widths, repeatRows=1, hAlign="CENTER")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CAD1D7")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    for row_index in range(1, len(rows)):
        if row_index % 2 == 0:
            table.setStyle(TableStyle([("BACKGROUND", (0, row_index), (-1, row_index), LIGHT_GRAY)]))
    return table


def table_flowable(name: str, styles: dict[str, ParagraphStyle]) -> KeepTogether:
    table_dir = ROOT / "artifacts" / "tables"
    if name == "data_audit":
        audit = pd.read_json(table_dir / "data_audit.json", typ="series")
        rows = [
            ["Audit item", "Result"],
            ["Valid 2025 arrest records", f"{int(audit['valid_arrests_loaded']):,}"],
            ["Assigned to a census tract", f"{int(audit['assigned_arrests']):,}"],
            ["Spatial assignment rate", f"{audit['assignment_rate']:.3%}"],
            ["NYC census tracts", f"{int(audit['census_tracts']):,}"],
            ["Exact ACS matches", f"{int(audit['acs_matched_tracts']):,}"],
            ["Supervised modeling tracts", f"{int(audit['modeling_tracts']):,}"],
            ["Gi* hotspots in modeling cohort", f"{int(audit['hotspot_tracts']):,}"],
        ]
        caption = "Table 1. Data-processing and merge audit."
        widths = [3.65 * inch, 1.8 * inch]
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
        caption = "Table 2. Nested NTA-grouped out-of-fold regression performance."
        widths = [1.5 * inch, 0.65 * inch, 0.65 * inch, 0.65 * inch, 0.6 * inch, 1.2 * inch]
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
        caption = "Table 3. RMSE in each NTA-grouped outer fold."
        widths = [1.55 * inch, 0.75 * inch, 0.75 * inch, 0.75 * inch, 0.75 * inch, 0.75 * inch]
    elif name == "diagnostics":
        frame = pd.read_csv(table_dir / "collinearity_diagnostics.csv").head(6)
        summary = pd.read_json(table_dir / "diagnostic_summary.json", typ="series")
        rows = [["Diagnostic item", "Value"]]
        rows.extend(
            [FEATURE_LABELS.get(row.feature, row.feature), f"VIF {row.vif:.2f}"]
            for row in frame.itertuples()
        )
        rows.append(
            ["Standardized XᵀX condition number", f"{summary['condition_number']:.2f}"]
        )
        caption = "Table 4. Collinearity diagnostics. The six largest VIF values are shown."
        widths = [3.8 * inch, 1.5 * inch]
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
        caption = "Table 5. Selected standardized coefficients from full-data descriptive fits."
        widths = [1.45 * inch, 0.75 * inch, 0.95 * inch, 0.65 * inch, 0.65 * inch, 0.85 * inch]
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
        caption = "Table 6. Hotspot classification results at a 0.5 probability threshold."
        widths = [1.85 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch, 0.65 * inch]
    else:
        raise ValueError(f"Unknown report table: {name}")
    return KeepTogether(
        [
            make_table(rows, styles, widths),
            Paragraph(caption, styles["caption"]),
            Spacer(1, 4),
        ]
    )


def figure_flowable(marker: str, styles: dict[str, ParagraphStyle]) -> KeepTogether:
    match = re.fullmatch(r"\[\[FIGURE:([^|]+)\|(.+)\]\]", marker)
    if not match:
        raise ValueError(f"Invalid figure marker: {marker}")
    filename, caption = match.groups()
    path = ROOT / "artifacts" / "figures" / filename
    image = Image(str(path))
    max_width = 6.35 * inch
    max_height = (6.15 if "map" in filename else 4.25) * inch
    scale = min(max_width / image.imageWidth, max_height / image.imageHeight)
    image.drawWidth = image.imageWidth * scale
    image.drawHeight = image.imageHeight * scale
    return KeepTogether(
        [
            Spacer(1, 5),
            image,
            Paragraph(inline_markup(caption), styles["caption"]),
        ]
    )


def title_page(styles: dict[str, ParagraphStyle]) -> list:
    return [
        Spacer(1, 0.95 * inch),
        Paragraph(
            "Explaining and Predicting Spatial Concentrations of Arrests in New York City",
            styles["title"],
        ),
        Paragraph(
            "A Comparison of Linear, Regularized, Dimension-Reduction, and Classification Models",
            styles["subtitle"],
        ),
        Table(
            [[""]],
            colWidths=[1.25 * inch],
            rowHeights=[4],
            style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), BLUE)]),
            hAlign="LEFT",
        ),
        Spacer(1, 0.45 * inch),
        Paragraph("Sunny Yueh", styles["meta"]),
        Paragraph("CS655 Final Project", styles["meta"]),
        Paragraph("Nested Model Comparison", styles["meta"]),
        Paragraph("November 2026", styles["meta"]),
        Spacer(1, 1.2 * inch),
        Paragraph(
            "<b>Study design</b><br/>2025 NYPD arrests + 2020–2024 ACS tract characteristics<br/>"
            "Nested grouped validation + seven regressions + a secondary classifier",
            ParagraphStyle(
                "TitleBox",
                parent=styles["body"],
                fontSize=10.2,
                leading=16,
                backColor=LIGHT_BLUE,
                borderColor=colors.HexColor("#BCD4E0"),
                borderWidth=0.7,
                borderPadding=14,
                alignment=TA_LEFT,
            ),
        ),
        PageBreak(),
    ]


def markdown_story(path: Path, styles: dict[str, ParagraphStyle]) -> list:
    lines = path.read_text(encoding="utf-8").splitlines()
    first_break = lines.index("[[PAGEBREAK]]")
    lines = lines[first_break + 1 :]
    story: list = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            story.append(Paragraph(inline_markup(" ".join(paragraph)), styles["body"]))
            paragraph.clear()

    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            flush_paragraph()
            index += 1
            continue
        if line == "[[PAGEBREAK]]":
            flush_paragraph()
            story.append(PageBreak())
        elif line.startswith("## "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(line[3:]), styles["h1"]))
        elif line.startswith("### "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(line[4:]), styles["h2"]))
        elif line.startswith("> "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(line[2:]), styles["equation"]))
        elif line.startswith("[[TABLE:"):
            flush_paragraph()
            name = line.removeprefix("[[TABLE:").removesuffix("]]" )
            story.append(table_flowable(name, styles))
        elif line.startswith("[[FIGURE:"):
            flush_paragraph()
            story.append(figure_flowable(line, styles))
        elif line.startswith("- "):
            flush_paragraph()
            items = []
            while index < len(lines) and lines[index].strip().startswith("- "):
                text = lines[index].strip()[2:]
                items.append(ListItem(Paragraph(inline_markup(text), styles["bullet"])))
                index += 1
            story.append(
                ListFlowable(
                    items,
                    bulletType="bullet",
                    start="circle",
                    leftIndent=18,
                    bulletFontName="Arial",
                    bulletFontSize=7,
                    spaceAfter=7,
                )
            )
            continue
        else:
            paragraph.append(line)
        index += 1
    flush_paragraph()
    return story


def draw_page(canvas, doc) -> None:
    canvas.saveState()
    canvas.setTitle("Explaining and Predicting Spatial Concentrations of Arrests in NYC")
    canvas.setAuthor("Sunny Yueh")
    page = canvas.getPageNumber()
    canvas.setFont("Arial", 7.5)
    canvas.setFillColor(MID_GRAY)
    canvas.drawCentredString(4.25 * inch, 0.38 * inch, str(page))
    canvas.restoreState()


def build_report(source: Path, output: Path) -> None:
    register_fonts()
    styles = make_styles()
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output),
        pagesize=LETTER,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.62 * inch,
        title="Explaining and Predicting Spatial Concentrations of Arrests in New York City",
        author="Sunny Yueh",
    )
    story = title_page(styles) + markdown_story(source, styles)
    doc.build(story, onFirstPage=draw_page, onLaterPages=draw_page)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the final-project report PDF.")
    parser.add_argument("--source", type=Path, default=ROOT / "report" / "final_report.md")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "pdf" / "NYC_Arrest_Hotspot_Final_Project_Draft.pdf",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    build_report(arguments.source, arguments.output)
