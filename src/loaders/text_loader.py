
from pathlib import Path

from src.ingestion import DocumentPage, resolve_document_id


SUPPORTED_TEXT_EXTENSIONS = {
    ".py",
    ".sql",
    ".json",
    ".yaml",
    ".yml",
    ".md",
    ".txt",
}


def extract_text(
    file_path: str | Path,
    *,
    tenant_id: str = "local",
    document_id: str | None = None,
    company: str | None = None,
    fiscal_period: str | None = None,
) -> list[DocumentPage]:
    """Extract text while preserving original physical line numbers."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file, received: {path}")

    if path.suffix.lower() not in SUPPORTED_TEXT_EXTENSIONS:
        raise ValueError(
            f"Unsupported text format: {path.suffix.lower()}"
        )

    resolved_id = resolve_document_id(
        path,
        tenant_id,
        document_id,
    )

    text = None
    last_error = None

    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            text = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError as error:
            last_error = error

    if text is None:
        raise ValueError(
            f"Could not decode text file '{path}'. "
            "Supported encodings: UTF-8 and CP1252."
        ) from last_error

    if not text.strip():
        return []

    total_lines = len(text.splitlines())

    return [
        DocumentPage(
            source=path.name,
            page_number=None,
            text=text,
            document_id=resolved_id,
            tenant_id=tenant_id,
            company=company,
            fiscal_period=fiscal_period,
            start_line=1,
            end_line=total_lines,
        )
    ]
