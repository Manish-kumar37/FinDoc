
import tempfile
from pathlib import Path

import numpy as np

from src.ingestion import DocumentPage
from src.chunking import chunk_pages
from src.vector_store import VectorStore


def main():
    source_code = """def lambda_handler(event, context):
    customer_id = event["customer_id"]
    print(customer_id)
    return {"statusCode": 200}
"""

    page = DocumentPage(
        source="lambda_handler.py",
        page_number=None,
        text=source_code,
        document_id="test-document-001",
        tenant_id="test-tenant",
        start_line=1,
        end_line=5,
    )

    chunks = chunk_pages(
        [page],
        chunk_size=45,
        overlap=10,
    )

    assert chunks, "No chunks were generated."

    for chunk in chunks:
        assert chunk.start_line is not None
        assert chunk.end_line is not None
        assert chunk.start_line <= chunk.end_line

    print("PASS: Source line ranges preserved during chunking.")

    with tempfile.TemporaryDirectory() as temp_dir:
        store = VectorStore(
            storage_path=str(Path(temp_dir) / "qdrant"),
            collection_name="test_line_provenance",
            vector_size=384,
        )

        try:
            vectors = np.zeros((len(chunks), 384), dtype=np.float32)

            store.add_chunks(chunks, vectors)

            records, _ = store.client.scroll(
                collection_name="test_line_provenance",
                limit=20,
                with_payload=True,
            )

            assert len(records) == len(chunks)

            for record in records:
                payload = record.payload

                assert payload["tenant_id"] == "test-tenant"
                assert payload["source"] == "lambda_handler.py"
                assert payload["start_line"] is not None
                assert payload["end_line"] is not None

            print("PASS: Line metadata persisted in Qdrant.")
            print("PASS: Tenant and document metadata preserved.")

            for record in records:
                payload = record.payload
                print(
                    f"{payload['source']}: "
                    f"lines {payload['start_line']}-"
                    f"{payload['end_line']}"
                )

        finally:
            store.close()

    print("\nAll line provenance tests passed.")


if __name__ == "__main__":
    main()
