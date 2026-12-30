from src.answer_generator import AnswerGenerator
from src.retrieval import HybridRetriever


TENANT_ID = "local"



def main():
    print("Initializing FinDoc AI Hybrid Search...")

    retriever = HybridRetriever(
        tenant_id=TENANT_ID,
        collection_name="findoc_chunks_v2",
    )

    answer_generator = AnswerGenerator()

    print("\nHybrid Search Ready!")
    print(f"Active tenant: {TENANT_ID}")
    print("Type 'exit' to quit.")

    try:
        while True:
            query = input("\nAsk FinDoc AI: ").strip()

            if query.lower() == "exit":
                break

            if not query:
                print("Please enter a question.")
                continue

            results = retriever.search(
                query=query,
                top_k=5,
                candidate_k=20,
            )

            print("\n===== HYBRID SEARCH RESULTS =====")

            if not results:
                print("No relevant evidence found.")
                continue

            for rank, result in enumerate(results, start=1):
                payload = result.payload

                print(f"\nRank: {rank}")
                print(f"Company: {payload.get('company')}")
                print(f"Source: {payload.get('source')}")
                print(f"Document ID: {payload.get('document_id')}")

                if payload.get("page_number") is not None:
                    print(f"Page: {payload['page_number']}")
                else:
                    print(f"Sheet: {payload.get('sheet_name')}")
                    print(f"Row: {payload.get('row_number')}")

                print(f"RRF Score: {result.rrf_score:.5f}")
                print(f"Rerank Score: {result.rerank_score:.4f}")
                print(f"Dense Score: {result.dense_score}")
                print(f"BM25 Score: {result.bm25_score:.4f}")

                print(f"\nText:\n{payload.get('text', '')[:600]}")
                print("-" * 60)

            # Generate answer AFTER displaying all retrieved evidence
            print("\n===== FINANCIAL ANSWER =====")

            answer = answer_generator.generate_answer(
                query=query,
                retrieved_results=results,
            )

            print(answer)
            print("=" * 60)

    finally:
        retriever.close()


if __name__ == "__main__":
    main()
