
import fitz
import pytest

from src.ingestion import extract_pdf


def create_pdf(path, pages):
    with fitz.open() as pdf:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        pdf.save(path)


def test_extracts_text_and_page_numbers(tmp_path):
    pdf_path = tmp_path / "financial_report.pdf"
    create_pdf(pdf_path, ["Revenue was 100 million.", ""])

    pages = extract_pdf(pdf_path)

    assert len(pages) == 1
    assert pages[0].source == "financial_report.pdf"
    assert pages[0].page_number == 1
    assert "Revenue was 100 million." in pages[0].text


def test_missing_pdf_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_pdf(tmp_path / "missing.pdf")


def test_pdf_without_extractable_text_raises_error(tmp_path):
    pdf_path = tmp_path / "empty.pdf"
    create_pdf(pdf_path, ["", ""])

    with pytest.raises(ValueError, match="No extractable text"):
        extract_pdf(pdf_path)
