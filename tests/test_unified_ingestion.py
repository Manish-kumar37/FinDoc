
import tempfile
from pathlib import Path

import pandas as pd
import pymupdf

from src.loaders import load_document
from src.chunking import chunk_pages


def create_test_pdf(path: Path):
    """Create a small PDF with two pages."""

    with pymupdf.open() as pdf:
        page1 = pdf.new_page()
        page1.insert_text(
            (50, 50),
            "Document intelligence testing page one."
        )

        page2 = pdf.new_page()
        page2.insert_text(
            (50, 50),
            "Document intelligence testing page two."
        )

        pdf.save(path)


def main():
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)

        # 1. Create PDF
        pdf_path = root / "sample.pdf"
        create_test_pdf(pdf_path)

        # 2. Create CSV
        csv_path = root / "sample.csv"
        pd.DataFrame({
            "company": ["TCS", "Reliance"],
            "revenue": [60000, 207911],
        }).to_csv(csv_path, index=False)

        # 3. Create Excel
        excel_path = root / "sample.xlsx"
        pd.DataFrame({
            "company": ["TCS", "Infosys"],
            "revenue": [60000, 35000],
        }).to_excel(excel_path, index=False)

        # 4. Create generic text/code files
        text_files = {
            "lambda_function.py": (
                "def lambda_handler(event, context):\n"
                "    customer_id = event['customer_id']\n"
                "    return customer_id\n"
            ),
            "query.sql": (
                "SELECT customer_id\n"
                "FROM transactions;\n"
            ),
            "config.yaml": (
                "service: payment-api\n"
                "runtime: python3.12\n"
            ),
            "data.json": '{"project": "FinDoc AI"}\n',
            "readme.md": "# Document Intelligence\n",
            "notes.txt": "Universal ingestion test.\n",
        }

        for filename, content in text_files.items():
            (root / filename).write_text(
                content,
                encoding="utf-8",
            )

        tenant_id = "unified-test-tenant"

        # 5. Load every document through the dispatcher
        loaded_documents = {}

        for file_path in root.iterdir():
            if not file_path.is_file():
                continue

            pages = load_document(
                file_path,
                tenant_id=tenant_id,
            )

            assert pages, f"No content extracted: {file_path.name}"

            for page in pages:
                assert page.tenant_id == tenant_id
                assert page.document_id
                assert page.source == file_path.name

            loaded_documents[file_path.name] = pages

            print(
                f"PASS: {file_path.name} extracted "
                f"({len(pages)} records)."
            )

        # 6. Verify PDF page provenance
        pdf_pages = loaded_documents["sample.pdf"]

        assert len(pdf_pages) == 2
        assert pdf_pages[0].page_number == 1
        assert pdf_pages[1].page_number == 2

        print("PASS: PDF page provenance preserved.")

        # 7. Verify CSV row provenance
        csv_pages = loaded_documents["sample.csv"]

        assert len(csv_pages) == 2
        assert csv_pages[0].row_number == 2
        assert csv_pages[1].row_number == 3

        print("PASS: CSV row provenance preserved.")

        # 8. Verify Excel sheet and row provenance
        excel_pages = loaded_documents["sample.xlsx"]

        assert len(excel_pages) == 2

        for page in excel_pages:
            assert page.sheet_name == "Sheet1"
            assert page.row_number is not None

        print("PASS: Excel sheet and row provenance preserved.")

        # 9. Verify text/code line provenance
        python_pages = loaded_documents["lambda_function.py"]

        assert len(python_pages) == 1
        assert python_pages[0].start_line == 1
        assert python_pages[0].end_line == 3

        print("PASS: Source-code line provenance preserved.")

        # 10. Verify chunking for all loaded documents
        total_chunks = 0

        for filename, pages in loaded_documents.items():
            chunks = chunk_pages(
                pages,
                chunk_size=120,
                overlap=20,
            )

            assert chunks, f"No chunks generated: {filename}"

            for chunk in chunks:
                assert chunk.tenant_id == tenant_id
                assert chunk.document_id
                assert chunk.chunk_id
                assert chunk.text.strip()

                if chunk.page_number is not None:
                    assert chunk.page_number >= 1

                if chunk.sheet_name is not None:
                    assert chunk.row_number is not None

                if filename.endswith(".py"):
                    assert chunk.start_line is not None
                    assert chunk.end_line is not None

            total_chunks += len(chunks)

        print("PASS: All document types successfully chunked.")
        print(f"Total documents: {len(loaded_documents)}")
        print(f"Total chunks: {total_chunks}")

    print("\nAll unified ingestion tests passed.")


if __name__ == "__main__":
    main()
