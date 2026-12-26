
from pathlib import Path

import pandas as pd

from src.ingestion import DocumentPage


def extract_csv(csv_path: str | Path) -> list[DocumentPage]:
    """Extract CSV rows while preserving original row metadata."""

    path = Path(csv_path)

    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError("Only .csv files are supported")

    df = pd.read_csv(path)

    df = df.dropna(how="all").dropna(axis=1, how="all")

    if df.empty:
        raise ValueError(f"No usable data found in {path.name}")

    documents = []

    for row_index, row in df.iterrows():

        values = []

        for column, value in row.items():

            if pd.isna(value):
                continue

            values.append(f"{column}: {value}")

        if not values:
            continue

        text = (
            f"CSV file: {path.name}\n"
            f"Financial data: "
            + " | ".join(values)
        )

        documents.append(
            DocumentPage(
                source=path.name,
                page_number=None,
                text=text,
                row_number=int(row_index) + 2,
            )
        )

    return documents
