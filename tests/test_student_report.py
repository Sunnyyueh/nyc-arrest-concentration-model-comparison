from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt

from scripts.build_student_report import build_student_report

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "report" / "final_report_student_style.md"


def test_builds_complete_student_style_report(tmp_path: Path) -> None:
    output = tmp_path / "student-report.docx"
    build_student_report(SOURCE, output)

    document = Document(output)
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    table_text = "\n".join(
        cell.text for table in document.tables for row in table.rows for cell in row.cells
    )
    all_text = f"{text}\n{table_text}"

    required_sections = [
        "Abstract",
        "1. Introduction",
        "2. Background",
        "3. Data",
        "4. Methodology",
        "4.2 Model training and configuration",
        "4.4 Assumptions and reproducibility",
        "5. Experiments and Results",
        "6. Discussion",
        "7. Conclusion",
        "References",
    ]
    assert not [section for section in required_sections if section not in text]

    required_content = [
        "training-set mean",
        "2,243",
        "13 predictors",
        "GroupKFold",
        "out-of-fold prediction",
        "Forward-BIC",
        "Elastic Net",
        "0.00017",
        "about 0.05",
        "practically tied",
        "does not show that lacking a vehicle causes arrests",
        "14 hotspot tracts",
        "533 false positives",
        "do not have neural-network layers",
        "mean inner-fold RMSE",
        "script-based pipeline",
        "not wrapped in a separate outer tuning loop",
        "exploratory and may be slightly optimistic",
        "Table 3. Training objectives, tuning choices, and observed outer-fold settings",
    ]
    assert not [phrase for phrase in required_content if phrase not in all_text]

    assert len(document.tables) >= 6
    assert len(document.inline_shapes) >= 5
    assert document.core_properties.author == "Sunny Yueh"
    assert document.core_properties.subject == "CS655 Final Project"

    section = document.sections[0]
    assert abs(section.page_width - Inches(8.5)) < 100
    assert abs(section.page_height - Inches(11)) < 100
    assert abs(section.top_margin - Inches(1)) < 100
    assert abs(section.left_margin - Inches(1)) < 100

    normal = document.styles["Normal"]
    assert normal.font.name == "Times New Roman"
    assert normal.font.size == Pt(12)

    words = re.findall(r"\b[A-Za-z0-9][A-Za-z0-9'-]*\b", all_text)
    assert 3_500 <= len(words) <= 5_500

    prohibited = ["delve", "groundbreaking", "robust framework", "comprehensive analysis"]
    lower_text = all_text.lower()
    assert not [phrase for phrase in prohibited if phrase in lower_text]
