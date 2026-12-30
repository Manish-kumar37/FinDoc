
from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pymupdf


@dataclass(frozen=True)
class DocumentPage:
    source: str
    page_number: int | None
    text: str

    # Document identity
    document_id: str
    tenant_id: str

    # Optional business metadata
    company: str | None = None
    fiscal_period: str | None = None

    # Existing citation metadata
    sheet_name: str | None = None
    row_number: int | None = None

    # Source-code and text-file citation metadata
    start_line: int | None = None
    end_line: int | None = None


def resolve_document_id(
    path: Path,
    tenant_id: str,
    document_id: str | None = None,
) -> str:
    """Return a stable ID for a document within a tenant."""

    if not tenant_id or not tenant_id.strip():
        raise ValueError("tenant_id cannot be empty")

    if document_id is not None:
        if not document_id.strip():
            raise ValueError("document_id cannot be empty")
        return document_id.strip()

    identity = f"{tenant_id}:{path.resolve()}"
    return str(uuid5(NAMESPACE_URL, identity))


def extract_pdf(
    pdf_path: str | Path,
    *,
    tenant_id: str = "local",
    document_id: str | None = None,
    company: str | None = None,
    fiscal_period: str | None = None,
) -> list[DocumentPage]:
    """Extract PDF text while preserving page metadata."""

    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    resolved_id = resolve_document_id(
        path,
        tenant_id,
        document_id,
    )

    pages = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if not text:
                continue

            pages.append(
                DocumentPage(
                    source=path.name,
                    page_number=page_number,
                    text=text,
                    document_id=resolved_id,
                    tenant_id=tenant_id,
                    company=company.strip() if company else None,
                    fiscal_period=(
                        fiscal_period.strip()
                        if fiscal_period else None
                    ),
                )
            )

    if not pages:
        raise ValueError(
            f"No extractable text found in {path.name}. "
            "The PDF may be scanned and require OCR."
        )

    return pages
