
import json
from pathlib import Path

from src.retrieval import HybridRetriever


def get_unique_pages(results, k=5):
    """Return top k unique pages while preserving retrieval order."""
    retrieved_pages = []

    for result in results:
        page = result.payload["page_number"]

        if page not in retrieved_pages:
            retrieved_pages.append(page)

        if len(retrieved_pages) == k:
            break

    return retrieved_pages


def recall_at_k(results, relevant_pages, k=5):
    retrieved_pages = set(get_unique_pages(results, k))
    relevant_pages = set(relevant_pages)

    return len(retrieved_pages & relevant_pages) / len(relevant_pages)


def reciprocal_rank(results, relevant_pages, k=5):
    relevant_pages = set(relevant_pages)
    retrieved_pages = get_unique_pages(results, k)

    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant_pages:
            return 1 / rank

    return 0.0


def main():
    dataset_path = Path("data/evaluation_questions.json")

    with dataset_path.open(encoding="utf-8") as file:
        questions = json.load(file)

    retriever = HybridRetriever()

    try:
        recall_scores = []
        reciprocal_scores = []

        for item in questions:
            question = item["question"]
            retrieval_query = item.get("retrieval_query", question)
            relevant_pages = item["relevant_pages"]

            # Retrieve more chunks to allow page deduplication
            results = retriever.search(
                query=retrieval_query,
                top_k=10,
                candidate_k=20,
            )

            unique_pages = get_unique_pages(results, k=5)

            recall = recall_at_k(
                results,
                relevant_pages,
                k=5,
            )

            mrr = reciprocal_rank(
                results,
                relevant_pages,
                k=5,
            )

            recall_scores.append(recall)
            reciprocal_scores.append(mrr)

            print(f"\nQuestion: {question}")
            print(f"Relevant pages: {relevant_pages}")
            print(f"Retrieved unique pages: {unique_pages}")
            print(f"Recall@5: {recall:.3f}")
            print(f"Reciprocal Rank: {mrr:.3f}")

        print("\n===== FINAL EVALUATION =====")
        print(
            f"Average Recall@5: "
            f"{sum(recall_scores) / len(recall_scores):.3f}"
        )
        print(
            f"Mean Reciprocal Rank: "
            f"{sum(reciprocal_scores) / len(reciprocal_scores):.3f}"
        )

    finally:
        retriever.close()


if __name__ == "__main__":
    main()
