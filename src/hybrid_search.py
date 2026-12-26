
from src.retrieval import HybridRetriever


def main():
    print("Initializing FinDoc AI Hybrid Search...")

    retriever = HybridRetriever()

    print("\nHybrid Search Ready!")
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

            for rank, result in enumerate(results, start=1):
                payload = result.payload

                print(f"\nRank: {rank}")
                print(f"Source: {payload['source']}")
                print(f"Page: {payload['page_number']}")

                print(
                    f"RRF Score: {result.rrf_score:.5f}"
                )

                print(
                    f"Rerank Score: {result.rerank_score:.4f}"
                )

                print(
                    f"Dense Score: {result.dense_score}"
                )

                print(
                    f"BM25 Score: {result.bm25_score:.4f}"
                )

                print(f"\nText:\n{payload['text'][:600]}")
                print("-" * 60)

    finally:
        retriever.close()


if __name__ == "__main__":
    main()
