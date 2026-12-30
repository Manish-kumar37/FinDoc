
import tempfile
from pathlib import Path

from src.loaders.text_loader import extract_text
from src.chunking import chunk_pages


def main():
    source_code = (
        "def lambda_handler(event, context):\n"
        "    customer_id = event['customer_id']\n"
        "    print(customer_id)\n"
        "    return {'statusCode': 200}\n"
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        file_path = Path(temp_dir) / "lambda_function.py"
        file_path.write_text(source_code, encoding="utf-8")

        pages = extract_text(
            file_path,
            tenant_id="test-tenant",
            document_id="test-document",
        )

        assert len(pages) == 1

        page = pages[0]

        assert page.text == source_code
        assert page.start_line == 1
        assert page.end_line == 4
        assert page.tenant_id == "test-tenant"

        print("PASS: Text extraction preserves original content.")
        print("PASS: Physical line numbers preserved.")

        chunks = chunk_pages(
            pages,
            chunk_size=60,
            overlap=10,
        )

        assert chunks

        for chunk in chunks:
            assert chunk.start_line is not None
            assert chunk.end_line is not None
            assert chunk.start_line <= chunk.end_line

        print("PASS: Text chunks preserve line provenance.")

    print("\nAll text loader tests passed.")


if __name__ == "__main__":
    main()
