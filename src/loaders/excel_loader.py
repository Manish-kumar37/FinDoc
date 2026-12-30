from pathlib import Path
import re

import pandas as pd

from src.ingestion import DocumentPage, resolve_document_id


COMPANY_COLUMNS = {
    "company",
    "companyname",
    "issuer",
    "issuername",
    "entity",
    "entityname",
    "organization",
    "organisation",
}

PERIOD_COLUMNS = {
    "fiscalperiod",
    "financialyear",
    "fiscalyear",
    "reportingperiod",
}


def normalize_column(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def clean_value(value) -> str | None:
    if pd.isna(value):
        return None

    result = str(value).strip()
    return result or None


def extract_excel(
    excel_path: str | Path,
    *,
    tenant_id: str = "local",
    document_id: str | None = None,
    company: str | None = None,
    fiscal_period: str | None = None,
) -> list[DocumentPage]:
    """Extract spreadsheet rows with structured identity and provenance."""

    path = Path(excel_path)

    if not path.is_file():
        raise FileNotFoundError(f"Excel file not found: {path}")

    if path.suffix.lower() not in {".xlsx", ".xls"}:
        raise ValueError("Only .xlsx and .xls files are supported")

    resolved_id = resolve_document_id(
        path, tenant_id, document_id
    )

    workbook = pd.ExcelFile(path)
    documents = []

    try:
        for sheet_name in workbook.sheet_names:
            df = pd.read_excel(
                workbook,
                sheet_name=sheet_name,
            )

            df = df.dropna(how="all").dropna(axis=1, how="all")

            if df.empty:
                continue

            df.columns = [
                str(column).strip()
                for column in df.columns
            ]

            company_column = next(
                (
                    column for column in df.columns
                    if normalize_column(column) in COMPANY_COLUMNS
                ),
                None,
            )

            period_column = next(
                (
                    column for column in df.columns
                    if normalize_column(column) in PERIOD_COLUMNS
                ),
                None,
            )

            for row_index, row in df.iterrows():
                values = []

                for column, value in row.items():
                    cleaned = clean_value(value)

                    if cleaned is not None:
                        values.append(f"{column}: {cleaned}")

                if not values:
                    continue

                row_company = (
                    clean_value(row[company_column])
                    if company_column else None
                )

                row_period = (
                    clean_value(row[period_column])
                    if period_column else None
                )

                documents.append(
                    DocumentPage(
                        source=path.name,
                        page_number=None,
                        text=(
                            f"Workbook: {path.name}\n"
                            f"Sheet: {sheet_name}\n"
                            "Spreadsheet data: "
                            + " | ".join(values)
                        ),
                        document_id=resolved_id,
                        tenant_id=tenant_id,
                        company=row_company or company,
                        fiscal_period=row_period or fiscal_period,
                        sheet_name=sheet_name,
                        row_number=int(row_index) + 2,
                    )
                )
    finally:
        workbook.close()

    if not documents:
        raise ValueError(
            f"No usable spreadsheet data found in {path.name}"
        )

    return documents
