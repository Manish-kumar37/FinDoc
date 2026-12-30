
from pathlib import Path

from src.ingestion import DocumentPage, extract_pdf
from src.loaders.excel_loader import extract_excel
from src.loaders.csv_loader import extract_csv
from src.loaders.text_loader import extract_text


TEXT_EXTENSIONS = {
    ".py",
    ".sql",
    ".json",
    ".yaml",
    ".yml",
    ".md",
    ".txt",
}


def load_document(
    file_path: str | Path,
    *,
    tenant_id: str = "local",
    document_id: str | None = None,
    company: str | None = None,
    fiscal_period: str | None = None,
) -> list[DocumentPage]:
    """Dispatch supported documents to their appropriate loaders."""

    path = Path(file_path)
    extension = path.suffix.lower()

    metadata = {
        "tenant_id": tenant_id,
        "document_id": document_id,
        "company": company,
        "fiscal_period": fiscal_period,
    }

    if extension == ".pdf":
        return extract_pdf(path, **metadata)

    if extension in {".xlsx", ".xls"}:
        return extract_excel(path, **metadata)

    if extension == ".csv":
        return extract_csv(path, **metadata)

    if extension in TEXT_EXTENSIONS:
        return extract_text(path, **metadata)

    raise ValueError(
        f"Unsupported file format: {extension}"
    )
