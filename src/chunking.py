
from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

from src.ingestion import DocumentPage


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    source: str
    page_number: int | None
    text: str

    # Ownership and document identity
    document_id: str
    tenant_id: str

    # Business metadata
    company: str | None = None
    fiscal_period: str | None = None

    # Existing citation metadata
    sheet_name: str | None = None
    row_number: int | None = None

    # Source-code and text-file citations
    start_line: int | None = None
    end_line: int | None = None


def chunk_pages(
    pages: list[DocumentPage],
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[TextChunk]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be between 0 and chunk_size - 1"
        )

    chunks = []
    step = chunk_size - overlap

    for page in pages:
        raw_text = page.text

        if not raw_text or not raw_text.strip():
            continue

        left_trim = len(raw_text) - len(raw_text.lstrip())
        text = raw_text.strip()

        if page.page_number is not None:
            location = f"page:{page.page_number}"

        elif page.sheet_name is not None:
            location = (
                f"sheet:{page.sheet_name}:row:{page.row_number}"
            )

        elif page.row_number is not None:
            location = f"row:{page.row_number}"

        elif page.start_line is not None:
            location = f"line:{page.start_line}:{page.end_line}"

        else:
            location = "document"

        start = 0
        chunk_number = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            if end < len(text):
                # Prefer a newline boundary for code and documents.
                boundary = text.rfind("\n", start, end)

                if boundary <= start + chunk_size // 2:
                    boundary = text.rfind(" ", start, end)

                if boundary > start + chunk_size // 2:
                    end = boundary

            segment = text[start:end]

            leading_trim = len(segment) - len(segment.lstrip())
            trailing_trim = len(segment.rstrip())

            chunk_text = segment.strip()

            if chunk_text:
                absolute_start = (
                    left_trim + start + leading_trim
                )
                absolute_end = (
                    left_trim + start + trailing_trim
                )

                start_line = (
                    raw_text.count("\n", 0, absolute_start) + 1
                )

                end_line = (
                    raw_text.count("\n", 0, absolute_end) + 1
                )

                identity = (
                    f"{page.tenant_id}:"
                    f"{page.document_id}:"
                    f"{location}:"
                    f"chunk:{chunk_number}"
                )

                chunk_id = str(
                    uuid5(NAMESPACE_URL, identity)
                )

                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        source=page.source,
                        page_number=page.page_number,
                        text=chunk_text,
                        document_id=page.document_id,
                        tenant_id=page.tenant_id,
                        company=page.company,
                        fiscal_period=page.fiscal_period,
                        sheet_name=page.sheet_name,
                        row_number=page.row_number,
                        start_line=start_line,
                        end_line=end_line,
                    )
                )

                chunk_number += 1

            start += step

    return chunks
