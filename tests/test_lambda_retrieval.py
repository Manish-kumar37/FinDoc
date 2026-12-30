
from pathlib import Path

from src.loaders import load_document
from src.chunking import chunk_pages
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


# Project configuration
FILE_PATH = Path("data/test_docs/lambda_function.py")

TENANT_ID = "local"

# Completely isolated from production Qdrant
STORAGE_PATH = "data/qdrant_lambda_test_v1"
COLLECTION_NAME = "lambda_function_test_v1"


QUESTIONS = [
    "What triggers this Lambda function?",
    "How does the function retrieve uploaded files from S3?",
    "Which AWS service does this function interact with?",
    "What happens when file processing succeeds?",
    "How are processing errors handled?",
    "Where is the uploaded file size calculated?",
]


def main():

    if not FILE_PATH.exists():
        raise FileNotFoundError(
            f"Lambda file not found: {FILE_PATH}"
        )

    print("\n========== LAMBDA DOCUMENT TEST ==========\n")

    # 1. Load document
    documents = load_document(
        FILE_PATH,
        tenant_id=TENANT_ID,
    )

    print(f"Document loaded: {FILE_PATH.name}")
    print(f"Records extracted: {len(documents)}")

    # 2. Create chunks
    chunks = chunk_pages(documents)

    print(f"Chunks created: {len(chunks)}")

    for chunk in chunks:
        print(
            f"Chunk: {chunk.chunk_id} | "
            f"Lines: {chunk.start_line}-{chunk.end_line}"
        )

    # 3. Generate embeddings
    print("\nLoading embedding model...")

    embedding_model = EmbeddingModel()

    texts = [chunk.text for chunk in chunks]
    vectors = embedding_model.embed_texts(texts)

    print(f"Embedding shape: {vectors.shape}")

    # 4. Store in isolated Qdrant collection
    store = VectorStore(
        storage_path=STORAGE_PATH,
        collection_name=COLLECTION_NAME,
        vector_size=vectors.shape[1],
    )

    try:
        store.add_chunks(chunks, vectors)

        print("\nDocument indexed successfully.")

        # 5. Retrieve answers to test questions
        print("\n========== RETRIEVAL TESTS ==========")

        for question in QUESTIONS:

            print(f"\nQUESTION: {question}")

            query_vector = embedding_model.embed_query(
                question
            )

            results = store.search(
                query_vector,
                limit=3,
                tenant_id=TENANT_ID,
            )

            if not results:
                print("No results found.")
                continue

            for rank, result in enumerate(results, start=1):

                payload = result.payload

                print(f"\nResult {rank}")
                print(f"Source: {payload.get('source')}")
                print(
                    f"Lines: "
                    f"{payload.get('start_line')}-"
                    f"{payload.get('end_line')}"
                )
                print(f"Text: {payload.get('text')}")

        print("\n========== TEST COMPLETED ==========")

    finally:
        store.close()


if __name__ == "__main__":
    main()
