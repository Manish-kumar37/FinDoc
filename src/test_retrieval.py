
from src.retrieval import HybridRetriever


TENANT_ID = "local"

TEST_STORAGE = "data/qdrant_test_v1"
TEST_COLLECTION = "findoc_chunks_test_v1"

TEST_QUERIES = [
    "What are the financial highlights of Reliance Industries?",
    "What was Reliance Industries' consolidated revenue?",
    "Explain the financial performance of Reliance Industries.",
]


def main():
    print("=" * 65)
    print("FINDOC AI - ISOLATED HYBRID RETRIEVAL TEST")
    print("=" * 65)

    retriever = HybridRetriever(
        tenant_id=TENANT_ID,
        storage_path=TEST_STORAGE,
        collection_name=TEST_COLLECTION,
    )

    try:
        # Verify that the correct collection was opened.
        assert retriever.store.collection_name == TEST_COLLECTION

        print("\nPASS: Correct test collection loaded.")
        print(f"Tenant: {TENANT_ID}")
        print(f"Collection: {TEST_COLLECTION}")
        print(f"Loaded documents: {len(retriever.documents)}")

        if not retriever.documents:
            raise AssertionError("No documents loaded.")

        # Verify tenant isolation in the loaded corpus.
        for payload in retriever.documents.values():
            assert payload.get("tenant_id") == TENANT_ID

        print("PASS: Tenant metadata verified.")

        # Run retrieval queries.
        for query in TEST_QUERIES:
            print("\n" + "=" * 65)
            print(f"QUERY: {query}")
            print("=" * 65)

            results = retriever.search(
                query=query,
                top_k=5,
                candidate_k=20,
            )

            if not results:
                print("No relevant evidence retrieved.")
                continue

            print(f"\nResults returned: {len(results)}")

            for rank, result in enumerate(results, start=1):
                payload = result.payload

                assert payload.get("tenant_id") == TENANT_ID
                assert payload.get("source")
                assert payload.get("text")

                print(f"\nRank: {rank}")
                print(f"Source: {payload.get('source')}")
                print(f"Document ID: {payload.get('document_id')}")

                if payload.get("page_number") is not None:
                    print(f"Page: {payload['page_number']}")

                elif payload.get("sheet_name") is not None:
                    print(
                        f"Sheet: {payload['sheet_name']} | "
                        f"Row: {payload.get('row_number')}"
                    )

                elif payload.get("row_number") is not None:
                    print(f"Row: {payload['row_number']}")

                elif payload.get("start_line") is not None:
                    print(
                        f"Lines: {payload['start_line']}-"
                        f"{payload.get('end_line')}"
                    )

                print(f"RRF Score: {result.rrf_score:.5f}")
                print(f"Rerank Score: {result.rerank_score:.4f}")
                print(f"Dense Score: {result.dense_score}")
                print(f"BM25 Score: {result.bm25_score:.4f}")
                print(f"Evidence: {payload['text'][:500]}")

            print("\nPASS: Retrieval returned tenant-owned evidence.")

        print("\n" + "=" * 65)
        print("HYBRID RETRIEVAL TEST COMPLETED")
        print("=" * 65)

    finally:
        retriever.close()


if __name__ == "__main__":
    main()
