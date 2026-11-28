from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

from PIL import Image as PILImage
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    Image,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "output" / "pdf" / "NYC_Arrest_Hotspot_Project_Study_Guide.pdf"
FIGURES = ROOT / "artifacts" / "figures"

NAVY = HexColor("#173A5E")
BLUE = HexColor("#2A88B7")
ORANGE = HexColor("#F28C00")
RED = HexColor("#C63D24")
INK = HexColor("#20262E")
GRAY = HexColor("#5F6C7B")
LIGHT_GRAY = HexColor("#F3F5F7")
PALE_BLUE = HexColor("#EAF4F8")
PALE_ORANGE = HexColor("#FFF1D6")
PALE_RED = HexColor("#FBE7E2")
LINE = HexColor("#CAD4DD")


def find_cjk_font() -> Path:
    candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/Library/Fonts/Arial Unicode.ttf"),
        Path.home() / "Library/Fonts/Arial Unicode.ttf",
        Path("/System/Library/Fonts/STHeiti Light.ttc"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No supported Chinese-capable font was found on this system.")


def register_fonts() -> dict[str, str]:
    font_path = find_cjk_font()
    regular = "StudyGuideCJK"
    if regular not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(regular, str(font_path)))
        pdfmetrics.registerFontFamily(
            regular,
            normal=regular,
            bold=regular,
            italic=regular,
            boldItalic=regular,
        )
    return {"regular": regular, "bold": regular}


def make_styles(fonts: dict[str, str]) -> dict[str, ParagraphStyle]:
    font = fonts["regular"]
    return {
        "cover_title": ParagraphStyle(
            "cover_title",
            fontName=font,
            fontSize=25,
            leading=34,
            textColor=colors.white,
            alignment=TA_LEFT,
            spaceAfter=12,
        ),
        "cover_subtitle": ParagraphStyle(
            "cover_subtitle",
            fontName=font,
            fontSize=12.5,
            leading=19,
            textColor=HexColor("#D8E9F3"),
            spaceAfter=8,
        ),
        "section": ParagraphStyle(
            "section",
            fontName=font,
            fontSize=18,
            leading=24,
            textColor=colors.white,
        ),
        "h2": ParagraphStyle(
            "h2",
            fontName=font,
            fontSize=13.2,
            leading=18,
            textColor=NAVY,
            spaceBefore=3,
            spaceAfter=5,
        ),
        "h3": ParagraphStyle(
            "h3",
            fontName=font,
            fontSize=10.5,
            leading=14,
            textColor=BLUE,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "body",
            fontName=font,
            fontSize=9.25,
            leading=13.6,
            textColor=INK,
            spaceAfter=5,
        ),
        "small": ParagraphStyle(
            "small",
            fontName=font,
            fontSize=7.9,
            leading=11.1,
            textColor=INK,
            spaceAfter=2,
        ),
        "tiny": ParagraphStyle(
            "tiny",
            fontName=font,
            fontSize=6.8,
            leading=9.2,
            textColor=INK,
        ),
        "caption": ParagraphStyle(
            "caption",
            fontName=font,
            fontSize=7.2,
            leading=10,
            textColor=GRAY,
            alignment=TA_CENTER,
            spaceBefore=2,
            spaceAfter=4,
        ),
        "english": ParagraphStyle(
            "english",
            fontName=font,
            fontSize=8.5,
            leading=12.3,
            textColor=NAVY,
            leftIndent=5,
            rightIndent=5,
            spaceAfter=2,
        ),
        "quote": ParagraphStyle(
            "quote",
            fontName=font,
            fontSize=10.2,
            leading=15.2,
            textColor=NAVY,
            leftIndent=8,
            rightIndent=8,
            alignment=TA_LEFT,
        ),
        "table_header": ParagraphStyle(
            "table_header",
            fontName=font,
            fontSize=7.6,
            leading=10,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "table_cell": ParagraphStyle(
            "table_cell",
            fontName=font,
            fontSize=7.25,
            leading=9.8,
            textColor=INK,
        ),
        "table_cell_center": ParagraphStyle(
            "table_cell_center",
            fontName=font,
            fontSize=7.25,
            leading=9.8,
            textColor=INK,
            alignment=TA_CENTER,
        ),
    }


def paragraph(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def section_banner(number: str, title: str, styles: dict[str, ParagraphStyle]) -> Table:
    title_style = styles["section"]
    if len(title) > 34:
        title_style = ParagraphStyle(
            "section_long",
            parent=styles["section"],
            fontSize=14.5,
            leading=18,
        )
    table = Table(
        [[paragraph(number, styles["section"]), paragraph(title, title_style)]],
        colWidths=[0.48 * inch, 6.58 * inch],
        rowHeights=[0.44 * inch],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("BACKGROUND", (0, 0), (0, 0), ORANGE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (0, 0), "CENTER"),
                ("LEFTPADDING", (1, 0), (1, 0), 10),
                ("BOX", (0, 0), (-1, -1), 0, NAVY),
            ]
        )
    )
    return table


def callout(
    title: str,
    body: str,
    styles: dict[str, ParagraphStyle],
    color: HexColor = BLUE,
    fill: HexColor = PALE_BLUE,
) -> Table:
    title_p = paragraph(f"<b>{title}</b>", styles["h3"])
    body_p = paragraph(body, styles["body"])
    table = Table([[title_p], [body_p]], colWidths=[7.02 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), fill),
                ("BOX", (0, 0), (-1, -1), 0.8, color),
                ("LINEBEFORE", (0, 0), (0, -1), 5, color),
                ("LEFTPADDING", (0, 0), (-1, -1), 11),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def bullet_list(items: Iterable[str], styles: dict[str, ParagraphStyle], color: HexColor = BLUE) -> Table:
    rows = []
    for item in items:
        rows.append(
            [
                paragraph("●", ParagraphStyle("bullet", parent=styles["body"], textColor=color, alignment=TA_CENTER)),
                paragraph(item, styles["body"]),
            ]
        )
    table = Table(rows, colWidths=[0.24 * inch, 6.76 * inch])
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (0, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return table


def scaled_image(path: Path, max_width: float, max_height: float) -> Image:
    with PILImage.open(path) as source:
        width, height = source.size
    scale = min(max_width / width, max_height / height)
    return Image(str(path), width=width * scale, height=height * scale)


def data_table(
    data: list[list[str | Paragraph]],
    styles: dict[str, ParagraphStyle],
    col_widths: list[float],
    header: bool = True,
    font_size: str = "table_cell",
) -> Table:
    formatted: list[list[Paragraph]] = []
    for row_index, row in enumerate(data):
        formatted_row = []
        for value in row:
            if isinstance(value, Paragraph):
                formatted_row.append(value)
            else:
                style = styles["table_header"] if header and row_index == 0 else styles[font_size]
                formatted_row.append(paragraph(str(value), style))
        formatted.append(formatted_row)
    table = Table(formatted, colWidths=col_widths, repeatRows=1 if header else 0)
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.45, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
        for row_index in range(1, len(formatted)):
            if row_index % 2 == 0:
                commands.append(("BACKGROUND", (0, row_index), (-1, row_index), LIGHT_GRAY))
    table.setStyle(TableStyle(commands))
    return table


def model_card(
    name: str,
    purpose: str,
    mechanism: str,
    reason: str,
    styles: dict[str, ParagraphStyle],
    accent: HexColor = BLUE,
) -> Table:
    table = Table(
        [
            [paragraph(f"<b>{name}</b>", styles["h2"])],
            [paragraph(f"<b>它在做什麼：</b>{purpose}", styles["small"])],
            [paragraph(f"<b>核心機制：</b>{mechanism}", styles["small"])],
            [paragraph(f"<b>為什麼放進報告：</b>{reason}", styles["small"])],
        ],
        colWidths=[3.38 * inch],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.8, LINE),
                ("LINEABOVE", (0, 0), (-1, 0), 4, accent),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def qa_block(
    question: str,
    chinese: str,
    english: str,
    styles: dict[str, ParagraphStyle],
) -> Table:
    rows = [
        [paragraph(f"<b>Q: {question}</b>", styles["h3"])],
        [paragraph(chinese, styles["small"])],
        [paragraph(f"<b>English answer:</b> {english}", styles["english"])],
    ]
    table = Table(rows, colWidths=[7.02 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PALE_BLUE),
                ("BACKGROUND", (0, 2), (-1, 2), HexColor("#F8FBFD")),
                ("BOX", (0, 0), (-1, -1), 0.6, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _page_footer(canvas: Canvas, document: BaseDocTemplate) -> None:
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(0.55 * inch, 0.42 * inch, 7.95 * inch, 0.42 * inch)
    canvas.setFont("StudyGuideCJK", 7.4)
    canvas.setFillColor(GRAY)
    canvas.drawString(0.58 * inch, 0.24 * inch, "NYC Arrest Hotspot Project - Presentation Study Guide")
    canvas.drawRightString(7.92 * inch, 0.24 * inch, str(document.page))
    canvas.restoreState()


def _cover_footer(canvas: Canvas, document: BaseDocTemplate) -> None:
    canvas.saveState()
    canvas.setFont("StudyGuideCJK", 7.4)
    canvas.setFillColor(HexColor("#D8E9F3"))
    canvas.drawString(0.65 * inch, 0.28 * inch, "Prepared for CS655 Final Project presentation review")
    canvas.drawRightString(7.85 * inch, 0.28 * inch, "November 2026")
    canvas.restoreState()


def build_pdf(output_path: Path) -> Path:
    fonts = register_fonts()
    styles = make_styles(fonts)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    document = BaseDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.55 * inch,
        title="NYC Arrest Hotspot Project Study Guide",
        author="Sunny Yueh",
        subject="Chinese study guide and oral-defense preparation for the CS655 final project",
    )
    cover_frame = Frame(0, 0, letter[0], letter[1], leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="cover")
    body_frame = Frame(
        document.leftMargin,
        document.bottomMargin,
        document.width,
        document.height,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="body",
    )
    document.addPageTemplates(
        [
            PageTemplate(
                id="Cover",
                frames=[cover_frame],
                onPage=_cover_footer,
                autoNextPageTemplate="Body",
            ),
            PageTemplate(id="Body", frames=[body_frame], onPage=_page_footer),
        ]
    )

    story: list[Flowable] = []

    # Page 1 - cover
    cover_table = Table(
        [
            [
                paragraph(
                    "理解你的 Final Project",
                    styles["cover_title"],
                )
            ],
            [
                paragraph(
                    "NYC Arrest Hotspot Model Comparison<br/>中文學習指南 + 英文口試問答",
                    styles["cover_subtitle"],
                )
            ],
            [
                paragraph(
                    "這份指南不是要你背模型名稱，而是讓你能回答：我在預測什麼、為什麼使用這些模型、模型有什麼差別、結果代表什麼，以及哪些話不能過度解讀。",
                    ParagraphStyle("cover_body", parent=styles["body"], textColor=colors.white, fontSize=10.8, leading=16),
                )
            ],
        ],
        colWidths=[6.95 * inch],
        rowHeights=[1.65 * inch, 0.92 * inch, 1.25 * inch],
    )
    cover_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 30),
                ("RIGHTPADDING", (0, 0), (-1, -1), 30),
                ("TOPPADDING", (0, 0), (-1, -1), 12),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    story.extend([cover_table, Spacer(1, 0.28 * inch)])
    stats = [
        ["278,953", "2,243", "13", "7 + 1"],
        ["2025 arrests", "modeled tracts", "ACS predictors", "regression + classifier"],
    ]
    stats_table = Table(
        [[paragraph(f"<b>{x}</b>", ParagraphStyle("stat", parent=styles["h2"], alignment=TA_CENTER, fontSize=18, textColor=ORANGE)) for x in stats[0]],
         [paragraph(x, ParagraphStyle("stat_label", parent=styles["small"], alignment=TA_CENTER, textColor=NAVY)) for x in stats[1]]],
        colWidths=[1.72 * inch] * 4,
        rowHeights=[0.45 * inch, 0.42 * inch],
    )
    stats_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PALE_BLUE),
                ("BOX", (0, 0), (-1, -1), 0.8, BLUE),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.extend(
        [
            stats_table,
            Spacer(1, 0.26 * inch),
            paragraph("<b>如何使用這份指南</b>", styles["h2"]),
            bullet_list(
                [
                    "第一次閱讀：先看第 2-4 頁，理解資料如何變成模型問題。",
                    "第二次閱讀：看第 5-12 頁，掌握每個模型、驗證方式與實際結果。",
                    "報告前複習：看第 13-15 頁，練習老師可能追問的英文回答。",
                ],
                styles,
                ORANGE,
            ),
            Spacer(1, 0.12 * inch),
            callout(
                "最重要的心態",
                "你不需要假裝模型很完美。真正有說服力的回答，是能說清楚模型為什麼被使用、它解決什麼問題、它沒有解決什麼問題。",
                styles,
                ORANGE,
                PALE_ORANGE,
            ),
            PageBreak(),
        ]
    )

    # Page 2 - overview
    story.extend(
        [
            section_banner("1", "研究問題與完整流程", styles),
            Spacer(1, 8),
            callout(
                "一句話研究問題",
                "紐約市 census tract 的人口、社會經濟與住房特徵，能不能幫助預測 2025 年逮捕事件的空間集中程度？",
                styles,
                BLUE,
                PALE_BLUE,
            ),
            Spacer(1, 8),
            paragraph("<b>這是一個 supervised learning problem</b>", styles["h2"]),
            data_table(
                [
                    ["元素", "本研究中的意思", "你可以怎麼說"],
                    ["Observation", "每一筆是一個 census tract", "分析單位不是個人，也不是單一 arrest record"],
                    ["X / Predictors", "13 個 ACS 人口、經濟與住房變數", "例如 poverty、unemployment、income、no vehicle"],
                    ["y / Outcome", "Local Getis-Ord Gi* z-score", "代表該 tract 與鄰近地區的逮捕集中程度"],
                    ["Main task", "Regression", "預測連續的 Gi* z-score"],
                    ["Secondary task", "Classification", "預測 Gi* 是否高於 1.96"],
                ],
                styles,
                [1.05 * inch, 2.65 * inch, 3.34 * inch],
            ),
            Spacer(1, 10),
            paragraph("<b>資料如何一步一步變成模型</b>", styles["h2"]),
            data_table(
                [
                    ["1. Arrest points", "2. Tract counts", "3. Spatial target", "4. ACS features", "5. Models"],
                    [
                        "清理 2025 年 NYPD arrests",
                        "把每筆逮捕配到 census tract",
                        "用鄰接關係計算 Gi*",
                        "合併 13 個社區特徵",
                        "比較 OLS、regularization、PCR",
                    ],
                ],
                styles,
                [1.4 * inch] * 5,
                font_size="table_cell_center",
            ),
            Spacer(1, 10),
            callout(
                "老師問 What's going on?",
                "回答重點不是程式步驟，而是：我把逮捕資料聚合到 tract，建立一個空間集中分數，再用 ACS 特徵比較多種課堂模型的預測與係數行為。",
                styles,
                ORANGE,
                PALE_ORANGE,
            ),
            Spacer(1, 6),
            paragraph(
                "<b>English summary:</b> This is a supervised-learning problem at the census-tract level. My predictors are 13 ACS variables, and my primary outcome is the Local Getis-Ord Gi* z-score calculated from 2025 arrest counts.",
                styles["english"],
            ),
            PageBreak(),
        ]
    )

    # Page 3 - data and target
    story.extend(
        [
            section_banner("2", "資料來源與 Gi* 預測目標", styles),
            Spacer(1, 7),
            data_table(
                [
                    ["資料", "用途", "需要記住的事"],
                    ["2025 NYPD Arrests", "278,953 筆有效位置，用來計算各 tract 的逮捕數", "只使用一個完整年度，控制 project scope"],
                    ["2020 Census Tracts", "提供 tract 邊界與相鄰關係", "每個 tract 是一筆 observation"],
                    ["2020-2024 ACS 5-year", "提供 13 個人口、經濟與住房 predictors", "五年估計提高 tract-level reliability；不是五年 arrest data"],
                ],
                styles,
                [1.55 * inch, 2.55 * inch, 2.94 * inch],
            ),
            Spacer(1, 7),
            paragraph("<b>為什麼不直接預測 arrest count？</b>", styles["h2"]),
            paragraph(
                "單一 tract 的高 count 可能只是孤立值。Gi* 同時考慮該 tract 與 Queen-contiguity 鄰居的 counts，因此更符合「一整片地區是否形成高值集中」的研究問題。",
                styles["body"],
            ),
            data_table(
                [
                    ["Gi* z-score", "空間意義", "本報告如何使用"],
                    ["高正值", "tract 周圍也有較高 arrest counts", "主要 regression 的高端；> 1.96 為次要 hotspot label"],
                    ["接近 0", "沒有明顯局部高值或低值集中", "大多數 tract 落在此附近"],
                    ["負值", "tract 位於相對低 arrest count 的集中區", "仍保留在 continuous regression outcome"],
                ],
                styles,
                [1.35 * inch, 2.45 * inch, 3.24 * inch],
            ),
            Spacer(1, 6),
            scaled_image(FIGURES / "gi_zscore_map.png", 6.5 * inch, 3.15 * inch),
            paragraph(
                "圖的閱讀方式：深紅表示較高的 positive Gi*，藍色表示 negative Gi*。模型要預測的是這個連續分數，不是直接預測地圖顏色。",
                styles["caption"],
            ),
            PageBreak(),
        ]
    )

    # Page 4 - preprocessing and validation
    story.extend(
        [
            section_banner("3", "資料處理與 Nested Grouped Cross-Validation", styles),
            Spacer(1, 7),
            paragraph("<b>模型看到的資料</b>", styles["h2"]),
            bullet_list(
                [
                    "2,243 個有人口且可用於建模的 tracts。",
                    "13 個 ACS predictors：population、age、income、unemployment、poverty、education、foreign-born、transit、vacancy、renter、no vehicle、rent、Gini。",
                    "部分變數先做合理轉換，例如 total population 使用 log transformation。",
                    "缺失值填補與 standardization 都只能從 training data 學習。",
                ],
                styles,
            ),
            Spacer(1, 7),
            data_table(
                [
                    ["Outer evaluation", "Inner tuning", "Training pipeline", "Untouched output"],
                    [
                        "5 個 NTA-grouped folds。每次保留一組地區做真正測試。",
                        "在 outer training data 裡再做 3 folds，選 alpha、rho 或 components。",
                        "Imputation、standardization、selection、PCA、fitting 全部在 training 內完成。",
                        "收集每個 tract 的 out-of-fold prediction，計算 RMSE、MAE、R-squared。",
                    ],
                ],
                styles,
                [1.76 * inch] * 4,
            ),
            Spacer(1, 10),
            callout(
                "為什麼按照 NTA 分組？",
                "相鄰 tracts 往往很相似。若完全 random split，鄰近地區可能同時進入 training 和 test，使結果過度樂觀。NTA grouping 在問：模型能不能預測沒有出現在 training data 的新鄰近地區？",
                styles,
            ),
            Spacer(1, 8),
            callout(
                "為什麼需要 nested CV？",
                "Inner folds 負責選參數，outer fold 負責公平考試。若用同一份 test data 選參數又報告成績，test information 就會影響模型選擇。",
                styles,
                ORANGE,
                PALE_ORANGE,
            ),
            Spacer(1, 8),
            paragraph("<b>Full-data fit 和 evaluation fit 不一樣</b>", styles["h2"]),
            paragraph(
                "報告中的最終係數與 selected features 來自所有 tracts 的 descriptive fit，用來解釋模型。真正的 predictive performance 則只來自 outer-fold predictions。不能把 full-data fit 的表現當成 test performance。",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    # Page 5 - baseline OLS BIC
    story.extend(
        [
            section_banner("4", "Mean Baseline、Full OLS 與 Forward-BIC", styles),
            Spacer(1, 8),
            Table(
                [[
                    model_card(
                        "Mean Baseline",
                        "完全不使用 ACS predictors，對每個 test tract 都預測 training mean。",
                        "沒有 feature effect，也沒有 tuning。",
                        "建立最低比較標準：複雜模型是否真的比『猜平均值』好？",
                        styles,
                        GRAY,
                    ),
                    model_card(
                        "Full OLS",
                        "同時使用全部 13 個 standardized predictors 預測 continuous Gi*。",
                        "選擇讓 squared error 最小的 coefficients；沒有 penalty。",
                        "提供最直接、可解釋的 coefficient reference。",
                        styles,
                        BLUE,
                    ),
                ]],
                colWidths=[3.47 * inch, 3.47 * inch],
            ),
            Spacer(1, 9),
            model_card(
                "Forward-BIC OLS",
                "從 intercept-only model 開始，每一步加入最能降低 BIC 的 predictor，直到沒有變數能繼續降低 BIC。",
                "BIC 同時衡量 fit 與 complexity；增加 predictor 必須帶來足夠改善，才能抵消模型變複雜的代價。選完後仍是未加 penalty 的 OLS。",
                "檢查少數 predictors 是否能達到和複雜模型相近的 prediction。",
                styles,
                ORANGE,
            ),
            Spacer(1, 10),
            data_table(
                [
                    ["問題", "Mean Baseline", "Full OLS", "Forward-BIC"],
                    ["使用 predictors？", "否", "全部 13 個", "只保留降低 BIC 的變數"],
                    ["係數 shrinkage？", "不適用", "沒有", "沒有"],
                    ["變數選擇？", "不適用", "沒有", "有，逐步選擇"],
                    ["主要價值", "比較基準", "容易解釋", "精簡與解釋兼顧"],
                ],
                styles,
                [1.55 * inch, 1.55 * inch, 1.75 * inch, 2.18 * inch],
            ),
            Spacer(1, 9),
            callout(
                "Forward-BIC 和 Lasso 不是同一件事",
                "Forward-BIC 是離散地逐步加入 predictors，最後重新估計一般 OLS。Lasso 是把所有 coefficients 一起估計，並使用 L1 penalty 把部分 coefficients 連續縮到 0。",
                styles,
                RED,
                PALE_RED,
            ),
            PageBreak(),
        ]
    )

    # Page 6 - regularization
    story.extend(
        [
            section_banner("5", "Ridge、Lasso 與 Elastic Net", styles),
            Spacer(1, 7),
            Table(
                [[
                    model_card(
                        "Ridge (L2)",
                        "保留所有 predictors，但把 coefficients 往 0 縮小。",
                        "L2 penalty 懲罰 squared coefficients。高度相關的 predictors 可以共同保留並分散影響。",
                        "ACS predictors 彼此相關，Ridge 可降低不穩定的大 coefficients。",
                        styles,
                        BLUE,
                    ),
                    model_card(
                        "Lasso (L1)",
                        "縮小 coefficients，並可將較弱的 coefficients 變成完全的 0。",
                        "L1 penalty 同時提供 regularization 與 variable selection。",
                        "檢查是否能用 sparse model 保持 predictive performance。",
                        styles,
                        ORANGE,
                    ),
                ]],
                colWidths=[3.47 * inch, 3.47 * inch],
            ),
            Spacer(1, 8),
            model_card(
                "Elastic Net (L1 + L2)",
                "同時進行 sparsity 與 stabilization：部分 coefficients 可變成 0，保留的 correlated predictors 又能被 L2 部分穩定。",
                "Alpha 控制整體 penalty；rho / l1_ratio 控制 L1 和 L2 的混合比例。",
                "當 ACS variables 重疊時，比單純 Lasso 更可能得到穩定的 predictor group。",
                styles,
                RED,
            ),
            Spacer(1, 8),
            data_table(
                [
                    ["模型", "測試的設定", "Full-data descriptive fit", "結果中的 sparsity"],
                    ["Ridge", "alpha: 0.1, 1, 10, 100", "alpha = 100", "13 predictors 全部保留"],
                    ["Lasso", "alpha: .001, .01, .05, .1", "alpha = .01", "6 個 nonzero"],
                    ["Elastic Net", "同一 alpha grid；rho: .25, .50, .75", "alpha = .05；rho = .50", "4 個 nonzero"],
                ],
                styles,
                [1.15 * inch, 2.38 * inch, 2.03 * inch, 1.48 * inch],
            ),
            Spacer(1, 8),
            callout(
                "一句話記憶",
                "Ridge：全部留下但縮小。Lasso：縮小而且可以刪除。Elastic Net：同時做 Lasso 的 selection 和 Ridge 的 stabilization。",
                styles,
                ORANGE,
                PALE_ORANGE,
            ),
            Spacer(1, 6),
            paragraph(
                "<b>為什麼一定要 standardize？</b> Penalty 會受到 predictor scale 影響。Income 以數萬美元表示，Gini 介於 0 和 1；若不標準化，penalty 對不同變數不公平。",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    # Page 7 - PCR and master table
    story.extend(
        [
            section_banner("6", "PCR 與模型差異總整理", styles),
            Spacer(1, 7),
            model_card(
                "Principal Components Regression (PCR)",
                "先對 standardized predictors 做 PCA，將原本相關的 13 個 variables 旋轉成互相 orthogonal 的 components，再用選定的 components 做 OLS。",
                "PCA 尋找最能解釋 X variation 的 directions；它不是直接尋找最能預測 y 的 directions。",
                "測試 dimension reduction 是否比原始 predictors 或 regularization 更有效。",
                styles,
                BLUE,
            ),
            Spacer(1, 7),
            callout(
                "PCR 為什麼沒有自動變好？",
                "Predictors 中 variance 很大的方向不一定最能預測 Gi*。Full-data PCR 選到 12 components，表示幾乎沒有大幅降低 13 個 predictors 的維度。Outer folds 多數選 4 components，則顯示選擇會隨 held-out NTA 改變。",
                styles,
                ORANGE,
                PALE_ORANGE,
            ),
            Spacer(1, 7),
            data_table(
                [
                    ["模型", "使用原始 variables", "Shrinkage", "可產生 exact 0", "主要 tuning", "主要取捨"],
                    ["Full OLS", "是，全部", "否", "否", "無", "最易解釋，但 correlated coefficients 可能不穩定"],
                    ["Forward-BIC", "是，subset", "否", "未選變數等同排除", "BIC stopping", "精簡，但 selection 是離散的"],
                    ["Ridge", "是，全部", "L2", "否", "alpha", "穩定，但不做 variable selection"],
                    ["Lasso", "是，subset", "L1", "是", "alpha", "Sparse，但 correlated variables 間可能不穩定"],
                    ["Elastic Net", "是，subset", "L1 + L2", "是", "alpha + rho", "兼顧 sparsity 與 stability"],
                    ["PCR", "否，改成 components", "間接降維", "不適用", "n_components", "解決 collinearity，但較難解釋"],
                ],
                styles,
                [0.88 * inch, 1.05 * inch, 0.78 * inch, 0.93 * inch, 0.88 * inch, 2.52 * inch],
                font_size="tiny",
            ),
            Spacer(1, 8),
            callout(
                "為什麼不使用 Random Forest？",
                "本研究刻意聚焦課堂教過的 linear、regularized、selection 與 dimension-reduction models，並重視 coefficients 的理解。Random Forest 可以是 future extension，但不是這份報告的主要學習目標。",
                styles,
                RED,
                PALE_RED,
            ),
            PageBreak(),
        ]
    )

    # Page 8 - metrics and results
    story.extend(
        [
            section_banner("7", "如何讀懂 Metrics 與整體模型結果", styles),
            Spacer(1, 7),
            data_table(
                [
                    ["Metric", "在問什麼？", "判讀方式"],
                    ["RMSE", "prediction 和 observed Gi* 的差距，較大的錯誤被加重", "越低越好；本報告主要排名依據"],
                    ["MAE", "平均 absolute error", "越低越好；比 RMSE 不容易被少數 extreme errors 影響"],
                    ["R-squared", "模型解釋多少 out-of-fold Gi* variation", "越高越好；0.17 不是 17% accuracy"],
                ],
                styles,
                [1.1 * inch, 3.42 * inch, 2.52 * inch],
            ),
            Spacer(1, 6),
            scaled_image(FIGURES / "regression_metrics.png", 6.7 * inch, 3.25 * inch),
            paragraph(
                "所有 feature-based models 都比 Mean Baseline 好，但彼此差異很小。橘色結論不是『某模型大勝』，而是 regularization、selection 和 dimension reduction 最後得到相近的 generalization error。",
                styles["caption"],
            ),
            data_table(
                [
                    ["模型", "RMSE", "MAE", "R-squared", "Complexity"],
                    ["Forward-BIC", "0.43264", "0.30082", "0.1689", "2 predictors"],
                    ["Elastic Net", "0.43281", "0.30170", "0.1683", "4 nonzero"],
                    ["Mean Baseline", "0.47617", "0.34107", "-0.0068", "1 mean"],
                ],
                styles,
                [1.62 * inch, 1.0 * inch, 1.0 * inch, 1.15 * inch, 2.27 * inch],
            ),
            Spacer(1, 5),
            callout(
                "正確結論",
                "ACS variables 提供有限但可測量的 predictive signal。最好的 R-squared 約 0.17，表示模型仍漏掉大部分與 extreme spatial concentration 有關的資訊。",
                styles,
                ORANGE,
                PALE_ORANGE,
            ),
            PageBreak(),
        ]
    )

    # Page 9 - stability
    story.extend(
        [
            section_banner("8", "為什麼最佳模型其實是 Practical Tie", styles),
            Spacer(1, 8),
            callout(
                "核心比較",
                "Forward-BIC RMSE = 0.43264；Elastic Net RMSE = 0.43281。差距只有 0.00017，但兩者跨 folds 的 RMSE standard deviation 約為 0.052 和 0.051。",
                styles,
            ),
            Spacer(1, 8),
            scaled_image(FIGURES / "regression_fold_rmse.png", 6.85 * inch, 4.05 * inch),
            paragraph(
                "藍點是每一個 outer fold 的 RMSE，橘色菱形是 pooled out-of-fold RMSE。Fold 之間的差距遠大於 Forward-BIC 與 Elastic Net 的平均差距。",
                styles["caption"],
            ),
            callout(
                "老師可能在測試你會不會過度排名",
                "如果只看第三位小數，Forward-BIC 最低；但 statistical and practical interpretation 應該承認兩者幾乎相同。不同 held-out NTAs 對 performance 的影響，比兩個模型之間的差距更大。",
                styles,
                ORANGE,
                PALE_ORANGE,
            ),
            Spacer(1, 8),
            paragraph(
                "<b>English answer:</b> Forward-BIC had the lowest pooled out-of-fold RMSE, but Elastic Net was effectively tied with it. Their RMSE difference was only 0.00017, which is much smaller than the fold-to-fold variation.",
                styles["english"],
            ),
            PageBreak(),
        ]
    )

    # Page 10 - coefficients
    story.extend(
        [
            section_banner("9", "Variable Selection、Coefficients 與因果限制", styles),
            Spacer(1, 7),
            scaled_image(FIGURES / "forward_bic_selection_frequency.png", 6.4 * inch, 3.0 * inch),
            paragraph(
                "No vehicle available 在 5 個 outer training samples 都被選入。Poverty、unemployment 與 log population 會交替，顯示部分 socioeconomic predictors 包含重疊資訊。",
                styles["caption"],
            ),
            data_table(
                [
                    ["No vehicle coefficient", "Full OLS", "Forward-BIC", "Ridge", "Lasso", "Elastic Net"],
                    ["Standardized value", "0.165", "0.179", "0.143", "0.160", "0.146"],
                ],
                styles,
                [1.75 * inch, 1.02 * inch, 1.16 * inch, 0.94 * inch, 0.94 * inch, 1.23 * inch],
            ),
            Spacer(1, 8),
            paragraph("<b>為什麼這個結果值得談？</b>", styles["h2"]),
            bullet_list(
                [
                    "同一個 predictor 在 selection folds 與不同 model families 中都維持 positive association，表示 predictive relationship 相對穩定。",
                    "Ridge 降低 coefficient magnitude，但不刪除 variables；Lasso 和 Elastic Net 可以產生 exact zeros。",
                    "Forward-BIC full fit 最後保留 no vehicle available 和 poverty 兩個 predictors。",
                ],
                styles,
            ),
            Spacer(1, 7),
            callout(
                "絕對不能說成因果",
                "Positive coefficient 不代表沒有車輛造成較高 arrest concentration。No vehicle 也可能代表 urban density、transit access、commercial activity 或其他 omitted context。這份研究是 predictive association，不是 causal inference。",
                styles,
                RED,
                PALE_RED,
            ),
            PageBreak(),
        ]
    )

    # Page 11 - diagnostics
    story.extend(
        [
            section_banner("10", "Prediction Errors 與 Spatial Residuals", styles),
            Spacer(1, 7),
            Table(
                [[
                    scaled_image(FIGURES / "best_model_scatter.png", 3.22 * inch, 3.02 * inch),
                    scaled_image(FIGURES / "best_model_residual_map.png", 3.22 * inch, 3.02 * inch),
                ]],
                colWidths=[3.5 * inch, 3.5 * inch],
                style=TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]),
            ),
            data_table(
                [
                    ["Observed vs. predicted", "Residual map"],
                    [
                        "Prediction 多集中在平均附近。Observed Gi* 很高時，模型通常預測得不夠高，出現 regression toward the mean。",
                        "Residual = observed - predicted。紅色表示 underprediction，藍色表示 overprediction，可看出錯誤在空間上的分布。",
                    ],
                ],
                styles,
                [3.5 * inch, 3.5 * inch],
            ),
            Spacer(1, 9),
            callout(
                "為什麼 overall RMSE 可能掩蓋問題？",
                "Extreme positive Gi* tracts 很少。模型只要把大量一般 tracts 預測在中心附近，就能得到不錯的 overall RMSE，但仍可能錯過最需要理解的 rare hotspots。",
                styles,
                ORANGE,
                PALE_ORANGE,
            ),
            Spacer(1, 8),
            callout(
                "Spatial limitation",
                "Residual map 看起來可能仍有空間結構，但本研究沒有對 residuals 執行正式 Moran's I test。因此只能說『可能仍有 spatial dependence』，不能宣稱已證明 residual autocorrelation。",
                styles,
                RED,
                PALE_RED,
            ),
            PageBreak(),
        ]
    )

    # Page 12 - classification
    story.extend(
        [
            section_banner("11", "Secondary Hotspot Classification", styles),
            Spacer(1, 8),
            callout(
                "Classification target",
                "Gi* > 1.96 定義為 positive hotspot。2,243 個 tracts 中只有 14 個 positives，positive rate 約 0.62%，是非常嚴重的 class imbalance。",
                styles,
                ORANGE,
                PALE_ORANGE,
            ),
            Spacer(1, 8),
            paragraph("<b>為什麼使用 Balanced Logistic Regression？</b>", styles["h2"]),
            paragraph(
                "一般 logistic model 可能幾乎全部預測為 negative，仍得到很高 accuracy。Balanced weighting 讓少數 positive observations 在 training loss 中得到較高權重，迫使模型注意 rare hotspots。",
                styles["body"],
            ),
            data_table(
                [
                    ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1"],
                    ["0.821", "0.046", "0.018", "0.714", "0.036"],
                ],
                styles,
                [1.4 * inch] * 5,
                font_size="table_cell_center",
            ),
            Spacer(1, 9),
            data_table(
                [
                    ["Metric", "這個結果代表什麼"],
                    ["Recall 0.714", "14 個 true hotspots 中找到 10 個。模型沒有漏掉大多數 positives。"],
                    ["Precision 0.018", "被預測為 hotspot 的 cases 中，只有約 1.8% 真的是 hotspot，false positives 非常多。"],
                    ["ROC-AUC 0.821", "排序能力看起來不錯，但在極端 imbalance 下不能單獨使用。"],
                    ["PR-AUC 0.046", "更直接反映 rare positive detection；結果仍然有限。"],
                ],
                styles,
                [1.3 * inch, 5.73 * inch],
            ),
            Spacer(1, 8),
            callout(
                "正確用途",
                "這個 classifier 比較適合做 risk ranking 或篩選需要進一步查看的 tracts，不適合把 0.5 threshold 當成精準的 yes/no hotspot rule。",
                styles,
            ),
            Spacer(1, 6),
            paragraph(
                "<b>English answer:</b> The target is extremely imbalanced. ROC-AUC can look reasonably strong, while precision and PR-AUC reveal that the model creates many false positives. I therefore interpret it as a ranking model, not a precise classifier.",
                styles["english"],
            ),
            PageBreak(),
        ]
    )

    # Page 13 - Q&A fundamentals
    story.extend(
        [
            section_banner("12", "老師可能追問的問題：研究設計", styles),
            Spacer(1, 6),
            qa_block(
                "What exactly are you predicting?",
                "Primary outcome 是每個 census tract 的 continuous Local Gi* z-score。Predictors 是 13 個 standardized ACS variables。",
                "My unit of analysis is the census tract. I use 13 standardized ACS predictors to predict the continuous Local Getis-Ord Gi* z-score calculated from 2025 arrest counts.",
                styles,
            ),
            Spacer(1, 5),
            qa_block(
                "Why Gi* instead of arrest count?",
                "研究問題是 spatial concentration，不只是 tract 內的 count。Gi* 同時考慮 tract 與 neighbors。",
                "I used Gi* because my research question is about spatial concentration, not only the number of arrests inside one tract. Gi* considers both the tract and its neighboring tracts.",
                styles,
            ),
            Spacer(1, 5),
            qa_block(
                "Why regression rather than classification?",
                "Gi* 原本是 continuous value。Regression 保留完整資訊；hotspot threshold 只作為 secondary analysis。",
                "The primary Gi* outcome is continuous, so regression preserves the full information in the z-score. The hotspot classifier is secondary because thresholding discards information.",
                styles,
            ),
            Spacer(1, 5),
            qa_block(
                "Why did you group cross-validation by NTA?",
                "Nearby tracts 很相似。NTA grouping 減少 spatial leakage，提供較困難但可信的 generalization test。",
                "Nearby tracts can be very similar. A random split could place neighboring tracts in both training and test data, so NTA grouping gives a more credible test on new neighborhood areas.",
                styles,
            ),
            Spacer(1, 5),
            qa_block(
                "Why nested cross-validation?",
                "Inner folds 選參數，outer folds 評估。這樣 test fold 不會參與 tuning。",
                "Nested cross-validation separates hyperparameter tuning from final evaluation. The inner folds select settings, and the untouched outer fold estimates generalization performance.",
                styles,
            ),
            PageBreak(),
        ]
    )

    # Page 14 - Q&A models and results
    story.extend(
        [
            section_banner("13", "老師可能追問的問題：模型與結果", styles),
            Spacer(1, 6),
            qa_block(
                "What is the difference between Ridge and Lasso?",
                "Ridge 使用 L2，縮小所有 coefficients 但通常不產生 0。Lasso 使用 L1，可把部分 coefficients 變成 0。",
                "Ridge uses an L2 penalty and keeps all predictors while shrinking their coefficients. Lasso uses an L1 penalty and can set weaker coefficients exactly to zero.",
                styles,
            ),
            Spacer(1, 5),
            qa_block(
                "How is Forward-BIC different from Lasso?",
                "Forward-BIC 一次加入一個 variable，最後估計 unpenalized OLS。Lasso 是一次估計全部 coefficients 並用 L1 penalty 產生 zeros。",
                "Forward BIC adds variables one at a time when they reduce BIC, then fits an unpenalized OLS model. Lasso estimates all coefficients together under an L1 penalty.",
                styles,
            ),
            Spacer(1, 5),
            qa_block(
                "Why use Elastic Net?",
                "ACS predictors 彼此相關。Elastic Net 結合 Lasso 的 sparsity 與 Ridge 的 stabilization。",
                "I used Elastic Net because the ACS predictors are correlated. It combines L1 sparsity with L2 stabilization, so it can select variables without relying only on Lasso's behavior among correlated predictors.",
                styles,
            ),
            Spacer(1, 5),
            qa_block(
                "Which model is best?",
                "Forward-BIC RMSE 最低，但只比 Elastic Net 低 0.00017，遠小於 fold variation，因此是 practical tie。",
                "Forward-BIC had the lowest pooled RMSE, but Elastic Net was effectively tied with it. Forward-BIC and Elastic Net are practically tied because the difference is much smaller than fold-to-fold variation.",
                styles,
            ),
            Spacer(1, 5),
            qa_block(
                "Does no vehicle availability cause arrest concentration?",
                "不可以這樣解釋。它可能 proxy urban density、transit、land use 或其他 omitted variables。",
                "No. I interpret it as a predictive association, not a causal effect. No-vehicle availability may also proxy for urban density, transit access, land use, or omitted context.",
                styles,
            ),
            PageBreak(),
        ]
    )

    # Page 15 - scripts and final review
    story.extend(
        [
            section_banner("14", "英文口試稿與最後速記", styles),
            Spacer(1, 6),
            Table(
                [[
                    [
                        paragraph("<b>30-second project explanation</b>", styles["h2"]),
                        paragraph(
                            "My project asks whether census-tract socioeconomic and housing characteristics can predict the spatial concentration of 2025 arrests in New York City. I calculated Local Gi* z-scores from tract arrest counts and used 13 ACS predictors. I compared OLS, Forward-BIC, Ridge, Lasso, Elastic Net, and PCR using nested NTA-grouped cross-validation. Forward-BIC and Elastic Net were practically tied, but the overall predictive signal was limited.",
                            styles["english"],
                        ),
                        Spacer(1, 5),
                        paragraph("<b>90-second model explanation</b>", styles["h2"]),
                        paragraph(
                            "OLS is my interpretable reference model. Forward-BIC tests whether a small subset of predictors can perform similarly. Ridge keeps all predictors but shrinks their coefficients, which helps with correlated variables. Lasso uses an L1 penalty and can set coefficients to zero. Elastic Net combines L1 sparsity with L2 stabilization. PCR replaces the original predictors with orthogonal components. I tuned the regularized models and PCR inside grouped inner folds and evaluated them only on untouched outer folds. The best models improved on the mean baseline, but their R-squared was only about 0.17, and they underpredicted extreme positive Gi* values.",
                            styles["english"],
                        ),
                    ],
                    [
                        paragraph("<b>七句一定要記住</b>", styles["h2"]),
                        bullet_list(
                            [
                                "My unit of analysis is the census tract.",
                                "My primary outcome is the continuous Local Gi* z-score.",
                                "OLS is the interpretable reference model.",
                                "Ridge keeps all predictors, while Lasso can set coefficients to zero.",
                                "Elastic Net combines L1 and L2 penalties.",
                                "Nested grouped cross-validation separates tuning from evaluation.",
                                "The results are predictive associations, not causal effects.",
                            ],
                            styles,
                            ORANGE,
                        ),
                    ],
                ]],
                colWidths=[3.52 * inch, 3.52 * inch],
                style=TableStyle(
                    [
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ("LINEAFTER", (0, 0), (0, 0), 0.6, LINE),
                    ]
                ),
            ),
            Spacer(1, 9),
            callout(
                "不要說這些話",
                "不要說『這是犯罪率』、『no vehicle 造成 arrests』、『Forward-BIC 明顯打敗所有模型』、『ROC-AUC 0.821 所以 classifier 很準』，或『R-squared 0.17 代表 17% accuracy』。",
                styles,
                RED,
                PALE_RED,
            ),
            Spacer(1, 7),
            callout(
                "最後的成熟結論",
                "ACS variables 確實改善 prediction，但 signal 有限。Simple Forward-BIC model 和 regularized Elastic Net 透過不同方法得到幾乎相同的 generalization error。模型最值得學習的不是誰排名第一，而是 selection、shrinkage、dimension reduction 和 validation 如何改變我們對結果的信心。",
                styles,
                BLUE,
                PALE_BLUE,
            ),
        ]
    )

    document.build(story)
    reader = PdfReader(output_path)
    print(f"Created {output_path.resolve()} ({len(reader.pages)} pages)")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the NYC arrest hotspot project study guide PDF.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_pdf(args.output)


if __name__ == "__main__":
    main()
