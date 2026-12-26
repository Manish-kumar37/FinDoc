
from dataclasses import dataclass

from src.ingestion import DocumentPage


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    source: str
    page_number: int | None
    text: str
    sheet_name: str | None = None
    row_number: int | None = None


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
        text = page.text.strip()
        start = 0

        # Preserve the existing PDF chunk ID format.
        if page.page_number is not None:
            location = f"p{page.page_number}"
        else:
            location = (
                f"s{page.sheet_name}:r{page.row_number}"
            )

        chunk_number = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            if end < len(text):
                boundary = text.rfind(" ", start, end)

                if boundary > start + chunk_size // 2:
                    end = boundary

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    TextChunk(
                        chunk_id=(
                            f"{page.source}:p{page.page_number}:c{len(chunks)}"
                            if page.page_number is not None
                            else (
                                f"{page.source}:{location}:c{chunk_number}"
                            )
                        ),
                        source=page.source,
                        page_number=page.page_number,
                        text=chunk_text,
                        sheet_name=page.sheet_name,
                        row_number=page.row_number,
                    )
                )

                chunk_number += 1

            start += step

    return chunks
