
from collections import Counter

from src.vector_store import VectorStore


def main():
    store = VectorStore()

    try:
        offset = None
        source_counts = Counter()
        samples = {}

        while True:
            points, next_offset = store.client.scroll(
                collection_name=store.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:
                payload = point.payload or {}

                source = payload.get("source", "UNKNOWN")
                source_counts[source] += 1

                if source not in samples:
                    samples[source] = payload

            if next_offset is None:
                break

            offset = next_offset

        print("\n===== SOURCE COUNTS =====")

        for source, count in source_counts.most_common():
            print(f"{source}: {count} chunks")

        print("\n===== SOURCE SAMPLES =====")

        for source, payload in samples.items():
            print(f"\nSource: {source}")
            print("Page:", payload.get("page_number"))
            print("Text:", payload.get("text", "")[:500])

    finally:
        store.close()


if __name__ == "__main__":
    main()
