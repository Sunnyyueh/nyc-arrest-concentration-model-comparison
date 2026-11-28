from pathlib import Path

from pypdf import PdfReader

from scripts.build_study_guide_pdf import build_pdf


def test_build_pdf_contains_required_sections(tmp_path: Path) -> None:
    output = build_pdf(tmp_path / "guide.pdf")
    reader = PdfReader(output)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    normalized_text = " ".join(text.split())

    assert 12 <= len(reader.pages) <= 15
    assert "研究問題與完整流程" in normalized_text
    assert "Ridge、Lasso 與 Elastic Net" in normalized_text
    assert "老師可能追問的問題" in normalized_text
    assert "Forward-BIC and Elastic Net are practically tied" in normalized_text
    assert output.stat().st_size > 500_000
