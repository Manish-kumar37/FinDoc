
from pathlib import Path

import pandas as pd

from src.ingestion import DocumentPage


def extract_excel(excel_path: str | Path) -> list[DocumentPage]:
    """
    Extract spreadsheet rows while preserving
    workbook, sheet and row metadata.
    """

    path = Path(excel_path)

    if not path.is_file():
        raise FileNotFoundError(f"Excel file not found: {path}")

    if path.suffix.lower() not in {".xlsx", ".xls"}:
        raise ValueError("Only .xlsx and .xls files are supported")

    workbook = pd.ExcelFile(path)

    documents = []

    for sheet_name in workbook.sheet_names:

        df = pd.read_excel(
            workbook,
            sheet_name=sheet_name,
        )

        # Remove completely empty rows and columns.
        df = df.dropna(how="all").dropna(axis=1, how="all")

        if df.empty:
            continue

        df.columns = [
            str(column).strip()
            for column in df.columns
        ]

        for row_index, row in df.iterrows():

            values = []

            for column, value in row.items():

                if pd.isna(value):
                    continue

                values.append(f"{column}: {value}")

            if not values:
                continue

            text = (
                f"Workbook: {path.name}\n"
                f"Sheet: {sheet_name}\n"
                f"Financial data: "
                + " | ".join(values)
            )

            documents.append(
                DocumentPage(
                    source=path.name,
                    page_number=None,
                    text=text,
                    sheet_name=sheet_name,
                    row_number=int(row_index) + 2,
                )
            )

    workbook.close()

    if not documents:
        raise ValueError(
            f"No usable spreadsheet data found in {path.name}"
        )

    return documents
