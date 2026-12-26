
from src.answer_generator import AnswerGenerator
from src.retrieval import HybridRetriever
from src.evidence_validator import EvidenceValidator


def main():
    print("Initializing FinDoc AI...")

    retriever = HybridRetriever()
    generator = AnswerGenerator()
    validator = EvidenceValidator()

    try:
        while True:
            query = input("\nAsk FinDoc AI: ").strip()

            if query.lower() == "exit":
                break

            if not query:
                print("Please enter a question.")
                continue

            print("\nRetrieving financial evidence...")

            results = retriever.search(
                query=query,
                top_k=5,
                candidate_k=20
            )
            print("\n===== DEBUG: RETRIEVED EVIDENCE =====")

            for i, result in enumerate(results, start=1):
                payload = result.payload

                print(f"\nEvidence {i}")
                print("Source:", payload.get("source"))
                print("Page:", payload.get("page_number"))
                print("Sheet:", payload.get("sheet_name"))
                print("Row:", payload.get("row_number"))
                print("Text:", payload.get("text", "")[:1000])

            print("\n===== END DEBUG =====")
            print("\nValidating retrieved evidence...")

            is_valid, message = validator.validate(
                query=query,
                retrieved_results=results
            )

            if not is_valid:
                print("\n========== FINDOC AI ANSWER ==========")
                print("I cannot confidently answer this question.")
                print("Reason:", message)
                print("=" * 45)
                continue

            print("Validation:", message)
            print("\nGenerating answer...")

            answer = generator.generate_answer(
                query=query,
                retrieved_results=results
            )

            print("\n========== FINDOC AI ANSWER ==========")
            print(answer)
            print("=" * 45)

    finally:
        retriever.close()


if __name__ == "__main__":
    main()
