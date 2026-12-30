
from pathlib import Path

from src.loaders import load_document
from src.chunking import chunk_pages
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


FILE_PATH = Path("data/test_docs/lambda_function.py")

QUESTIONS = [
    {
        "question": "What triggers this Lambda function?",
        "expected": ['event["Records"]', '"s3"'],
    },
    {
        "question": "How does the function retrieve uploaded files from S3?",
        "expected": ["get_object", "Bucket=bucket_name", "Key=file_key"],
    },
    {
        "question": "Which AWS service does this function interact with?",
        "expected": ['boto3.client("s3")'],
    },
    {
        "question": "What happens when file processing succeeds?",
        "expected": ['"statusCode": 200', '"status": "SUCCESS"'],
    },
    {
        "question": "How are processing errors handled?",
        "expected": ["except Exception as error", '"statusCode": 500'],
    },
    {
        "question": "Where is the uploaded file size calculated?",
        "expected": ['"file_size": len(file_content)'],
    },
]


def main():

    documents = load_document(
        FILE_PATH,
        tenant_id="local",
    )

    chunks = chunk_pages(documents)

    model = EmbeddingModel()

    vectors = model.embed_texts(
        [chunk.text for chunk in chunks]
    )

    store = VectorStore(
        storage_path="data/qdrant_lambda_quality_v1",
        collection_name="lambda_quality_v1",
        vector_size=vectors.shape[1],
    )

    passed = 0

    try:
        store.add_chunks(chunks, vectors)

        print("\n========== RETRIEVAL QUALITY ==========")

        for test in QUESTIONS:

            query_vector = model.embed_query(
                test["question"]
            )

            results = store.search(
                query_vector,
                limit=2,
                tenant_id="local",
            )

            retrieved_text = "\n".join(
                result.payload["text"]
                for result in results
            )

            missing = [
                evidence
                for evidence in test["expected"]
                if evidence not in retrieved_text
            ]

            success = not missing

            if success:
                passed += 1

            print(
                f"\n{'PASS' if success else 'FAIL'}: "
                f"{test['question']}"
            )

            if missing:
                print("Missing evidence:", missing)

            for result in results:
                print(
                    "Retrieved:",
                    result.payload["source"],
                    f"Lines {result.payload['start_line']}-"
                    f"{result.payload['end_line']}",
                )

        print(
            f"\nFINAL SCORE: {passed}/{len(QUESTIONS)}"
        )

    finally:
        store.close()


if __name__ == "__main__":
    main()
