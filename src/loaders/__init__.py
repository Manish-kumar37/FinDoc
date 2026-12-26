
from pathlib import Path

from src.ingestion import DocumentPage, extract_pdf
from src.loaders.excel_loader import extract_excel
from src.loaders.csv_loader import extract_csv


def load_document(file_path: str | Path) -> list[DocumentPage]:
    """Automatically select the correct document loader."""

    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        return extract_pdf(path)

    if extension in {".xlsx", ".xls"}:
        return extract_excel(path)

    if extension == ".csv":
        return extract_csv(path)

    raise ValueError(
        f"Unsupported file format: {extension}"
    )
