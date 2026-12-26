
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class DocumentPage:
    source: str
    page_number: int | None
    text: str
    sheet_name: str | None = None
    row_number: int | None = None


def extract_pdf(pdf_path: str | Path) -> list[DocumentPage]:
    """Extract searchable text from a PDF, preserving page metadata."""

    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    pages = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append(
                    DocumentPage(
                        source=path.name,
                        page_number=page_number,
                        text=text,
                    )
                )

    if not pages:
        raise ValueError(
            f"No extractable text found in PDF: {path.name}. "
            "It may be scanned and require OCR."
        )

    return pages
