
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


def main():
    print("Loading embedding model...")
    model = EmbeddingModel()

    store = VectorStore()

    print("\nFinDoc AI Semantic Search")
    print("Type 'exit' to quit.")

    try:
        while True:
            query = input("\nAsk a financial question: ").strip()

            if query.lower() == "exit":
                print("Goodbye!")
                break

            if not query:
                print("Please enter a question.")
                continue

            query_vector = model.embed_query(query)

            results = store.search(
                query_vector,
                limit=5
            )

            print("\n--- Retrieved Financial Evidence ---")

            if not results:
                print("No relevant results found.")
                continue

            for i, result in enumerate(results, start=1):
                payload = result.payload

                print(f"\nResult {i}")
                print(f"Source: {payload['source']}")
                if payload.get("page_number") is not None:
                    print(f"Page: {payload['page_number']}")

                elif payload.get("sheet_name"):
                    print(
                        f"Sheet: {payload['sheet_name']} | "
                        f"Row: {payload.get('row_number')}"
                    )

                else:
                    print(f"Row: {payload.get('row_number')}")
                print(f"Similarity: {result.score:.4f}")
                print(f"Text: {payload['text'][:500]}")

    finally:
        store.close()


if __name__ == "__main__":
    main()
