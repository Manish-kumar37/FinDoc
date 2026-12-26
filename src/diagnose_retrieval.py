
from src.retrieval import HybridRetriever, reciprocal_rank_fusion, tokenize


def print_ranking(title, ranking, documents, scores=None, limit=20):
    print(f"\n{'=' * 80}")
    print(title)
    print("=" * 80)

    for rank, doc_id in enumerate(ranking[:limit], start=1):
        payload = documents[doc_id]
        page = payload["page_number"]
        chunk_id = payload["chunk_id"]

        score_text = ""
        if scores is not None:
            score_text = f" | Score: {scores.get(doc_id, 0):.4f}"

        marker = " <-- TARGET PAGE" if page == 5 else ""

        print(
            f"{rank:02d}. Page {page} | "
            f"{chunk_id}{score_text}{marker}"
        )


def main():
    query = (
        "Reliance Industries FY 2025-26 consolidated financial "
        "performance revenue growth EBITDA profit after tax PAT "
        "cash profit financial results"
    )

    retriever = HybridRetriever()

    try:
        # 1. Dense retrieval
        query_vector = retriever.embedding_model.embed_query(query)

        dense_results = retriever.store.search(
            query_vector,
            limit=100,
        )

        dense_ranking = [str(r.id) for r in dense_results]

        dense_scores = {
            str(r.id): float(r.score)
            for r in dense_results
        }

        print_ranking(
            "STAGE 1: DENSE RETRIEVAL",
            dense_ranking,
            retriever.documents,
            dense_scores,
        )

        # 2. BM25 retrieval
        query_tokens = tokenize(query)
        bm25_array = retriever.bm25.get_scores(query_tokens)

        bm25_indices = sorted(
            range(len(bm25_array)),
            key=lambda i: bm25_array[i],
            reverse=True,
        )[:100]

        bm25_ranking = [
            retriever.doc_ids[i] for i in bm25_indices
        ]

        bm25_scores = {
            retriever.doc_ids[i]: float(bm25_array[i])
            for i in bm25_indices
        }

        print_ranking(
            "STAGE 2: BM25 RETRIEVAL",
            bm25_ranking,
            retriever.documents,
            bm25_scores,
        )
        # Inspect the ranks of important page 5 chunks
        target_chunks = ["c30", "c31", "c35", "c36", "c40"]

        print("\n" + "=" * 80)
        print("TARGET CHUNK RANK ANALYSIS")
        print("=" * 80)

        for target in target_chunks:
            matches = [
                doc_id for doc_id in retriever.doc_ids
                if retriever.documents[doc_id]["chunk_id"].endswith(target)
                and retriever.documents[doc_id]["page_number"] == 5
            ]

            for doc_id in matches:
                dense_rank = (
                    dense_ranking.index(doc_id) + 1
                    if doc_id in dense_ranking else "Not in top 100"
                )

                bm25_rank = (
                    bm25_ranking.index(doc_id) + 1
                    if doc_id in bm25_ranking else "Not in top 100"
                )

                print(f"\nChunk: {target}")
                print(f"Dense rank: {dense_rank}")
                print(f"BM25 rank: {bm25_rank}")
        # 3. Reciprocal Rank Fusion
        fused_scores = reciprocal_rank_fusion(
            [dense_ranking, bm25_ranking]
        )

        candidate_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True,
        )

        print_ranking(
            "STAGE 3: RRF CANDIDATES",
            candidate_ids,
            retriever.documents,
            fused_scores,
            limit=40,
        )

        # 4. Cross-encoder reranking
        pairs = [
            (query, retriever.documents[doc_id]["text"])
            for doc_id in candidate_ids
        ]

        rerank_scores = retriever.reranker.predict(
            pairs,
            show_progress_bar=False,
        )

        reranked = sorted(
            zip(candidate_ids, rerank_scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        print("\n" + "=" * 80)
        print("STAGE 4: CROSS-ENCODER RERANKING")
        print("=" * 80)

        for rank, (doc_id, score) in enumerate(
            reranked[:20], start=1
        ):
            payload = retriever.documents[doc_id]
            page = payload["page_number"]

            marker = " <-- TARGET PAGE" if page == 5 else ""

            print(
                f"{rank:02d}. Page {page} | "
                f"Score: {float(score):.4f} | "
                f"{payload['chunk_id']}{marker}"
            )

        # 5. Show every page 5 chunk that survived RRF
        print("\n" + "=" * 80)
        print("ALL PAGE 5 CHUNKS THAT REACHED RERANKING")
        print("=" * 80)

        target_chunks = [
            (doc_id, float(score))
            for doc_id, score in reranked
            if retriever.documents[doc_id]["page_number"] == 5
        ]

        if not target_chunks:
            print("No page 5 chunks reached the reranker.")
        else:
            for doc_id, score in target_chunks:
                payload = retriever.documents[doc_id]
                print(f"\nChunk: {payload['chunk_id']}")
                print(f"Rerank score: {score:.4f}")
                print(payload["text"][:500])
                print("-" * 60)

    finally:
        retriever.close()


if __name__ == "__main__":
    main()
