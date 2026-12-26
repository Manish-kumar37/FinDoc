
from qdrant_client import models

from src.vector_store import VectorStore


def main():

    store = VectorStore()

    try:
        filenames = [
            "sample_financials.xlsx",
            "sample_financials.csv",
        ]

        for filename in filenames:

            results, _ = store.client.scroll(
                collection_name=store.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source",
                            match=models.MatchValue(
                                value=filename
                            ),
                        )
                    ]
                ),
                limit=20,
                with_payload=True,
                with_vectors=False,
            )

            print(f"\nSOURCE: {filename}")
            print(f"RECORDS: {len(results)}")

            for point in results:
                print("\n", point.payload)

    finally:
        store.close()


if __name__ == "__main__":
    main()
