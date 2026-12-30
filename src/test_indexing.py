
from pathlib import Path

from qdrant_client import QdrantClient

from src.preview_indexing import (
    discover_files,
    validate_chunks,
    TENANT_ID,
)
from src.loaders import load_document
from src.chunking import chunk_pages
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore

TEST_STORAGE = Path("data/qdrant_test_v1")
TEST_COLLECTION = "findoc_chunks_test_v1"
VECTOR_SIZE = 384

def main():
    print("=" * 60)
    print("FINDOC AI - ISOLATED QDRANT INDEXING TEST")
    print("=" * 60)

    # Refuse to reuse an existing test database.
    if TEST_STORAGE.exists():
        raise FileExistsError(
            f"{TEST_STORAGE} already exists. "
            "Refusing to reuse or overwrite it. "
            "Choose a fresh test directory before proceeding."
        )

    files = discover_files()

    if not files:
        raise FileNotFoundError("No supported documents found.")

    all_chunks = []

    for file_path in files:
        print(f"\nProcessing: {file_path.name}")

        pages = load_document(
            file_path,
            tenant_id=TENANT_ID,
        )

        chunks = chunk_pages(pages)
        all_chunks.extend(chunks)

        print(f"Records: {len(pages)}")
        print(f"Chunks: {len(chunks)}")

    validate_chunks(all_chunks)

    print(f"\nTotal chunks: {len(all_chunks)}")
    print("PASS: Chunk validation")

    print("\nGenerating embeddings...")

    embedding_model = EmbeddingModel()

    vectors = embedding_model.embed_texts(
        [chunk.text for chunk in all_chunks]
    )

    if vectors.shape != (len(all_chunks), VECTOR_SIZE):
        raise ValueError(
            f"Unexpected embedding shape: {vectors.shape}"
        )

    print(f"Embedding shape: {vectors.shape}")
    print("PASS: Embedding validation")

    print("\nCreating isolated Qdrant test database...")

    store = VectorStore(
        storage_path=str(TEST_STORAGE),
        collection_name=TEST_COLLECTION,
        vector_size=VECTOR_SIZE,
    )

    try:
        # Write only to the new test database.
        store.add_chunks(all_chunks, vectors)

        print("PASS: Chunks inserted into test collection.")

        # Verify the stored point count.
        count_result = store.client.count(
            collection_name=TEST_COLLECTION,
            exact=True,
        )

        stored_count = count_result.count

        print(f"Stored points: {stored_count}")

        if stored_count != len(all_chunks):
            raise AssertionError(
                f"Expected {len(all_chunks)} points, "
                f"found {stored_count}"
            )

        # Inspect stored metadata.
        records, _ = store.client.scroll(
            collection_name=TEST_COLLECTION,
            limit=10,
            with_payload=True,
            with_vectors=False,
        )

        if not records:
            raise AssertionError("No records found in Qdrant.")

        for record in records:
            payload = record.payload

            assert payload["tenant_id"] == TENANT_ID
            assert payload["document_id"]
            assert payload["source"]
            assert payload["text"]

        print("PASS: Stored metadata verified.")

        # Verify tenant-filtered vector search.
        search_vector = vectors[0]

        results = store.search(
            search_vector,
            limit=5,
            tenant_id=TENANT_ID,
        )

        if not results:
            raise AssertionError("Vector search returned no results.")

        print(f"PASS: Vector search returned {len(results)} results.")

    finally:
        store.close()

    print("\n" + "=" * 60)
    print("ISOLATED INDEXING TEST PASSED")
    print("=" * 60)
    print(f"Documents: {len(files)}")
    print(f"Chunks indexed: {len(all_chunks)}")
    print(f"Points stored: {stored_count}")
    print(f"Collection: {TEST_COLLECTION}")
    print(f"Storage: {TEST_STORAGE}")
    print("\nExisting Qdrant database was not modified.")

if __name__ == "__main__":
    main()