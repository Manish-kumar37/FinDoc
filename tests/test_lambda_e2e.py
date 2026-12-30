
from src.retrieval import HybridRetriever
from src.answer_generator import AnswerGenerator


STORAGE_PATH = "data/qdrant_lambda_test_v1"
COLLECTION_NAME = "lambda_function_test_v1"
TENANT_ID = "local"

QUESTIONS = [
    "What triggers this Lambda function?",
    "How does the function retrieve uploaded files from S3?",
    "Which AWS service does this function interact with?",
    "What happens when file processing succeeds?",
    "How are processing errors handled?",
    "Where is the uploaded file size calculated?",
    "What DynamoDB table does this function update?",
]


def main():

    retriever = HybridRetriever(
        tenant_id=TENANT_ID,
        storage_path=STORAGE_PATH,
        collection_name=COLLECTION_NAME,
    )

    try:
        generator = AnswerGenerator()

        print("\n========== FINDOC AI: LAMBDA E2E TEST ==========")

        for index, question in enumerate(QUESTIONS, start=1):

            print(f"\n{'=' * 65}")
            print(f"TEST {index}: {question}")
            print("=" * 65)

            # Step 1: Hybrid retrieval
            results = retriever.search(
                question,
                top_k=3,
                candidate_k=6,
            )

            print(f"\nRetrieved evidence: {len(results)}")

            for rank, result in enumerate(results, start=1):

                payload = result.payload

                print(
                    f"\nEvidence {rank}: "
                    f"{payload.get('source')}"
                )

                print(
                    f"Location: Lines "
                    f"{payload.get('start_line')}-"
                    f"{payload.get('end_line')}"
                )

                print(
                    f"Rerank score: {result.rerank_score:.4f}"
                )

            # Step 2: LLM answer generation
            answer = generator.generate_answer(
                question,
                results,
            )

            print("\nGENERATED ANSWER:")
            print("-" * 65)
            print(answer)

        print("\n========== E2E TEST COMPLETED ==========")

    finally:
        retriever.close()


if __name__ == "__main__":
    main()
