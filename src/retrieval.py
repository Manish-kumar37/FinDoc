
import re
from collections import defaultdict
from dataclasses import dataclass

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


def tokenize(text: str) -> list[str]:
    """Simple lowercase word tokenizer."""
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 60,
) -> dict[str, float]:
    """Combine ranked document IDs using RRF."""

    if k <= 0:
        raise ValueError("k must be positive")

    scores = defaultdict(float)

    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)

    return dict(scores)


@dataclass
class RetrievedDocument:
    point_id: str
    payload: dict
    rrf_score: float
    rerank_score: float
    dense_score: float | None
    bm25_score: float


class HybridRetriever:

    def __init__(
        self,
        storage_path: str = "data/qdrant",
        collection_name: str = "findoc_chunks",
        embedding_model_name: str = (
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
        reranker_name: str = (
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),
    ):
        self.store = VectorStore(
            storage_path=storage_path,
            collection_name=collection_name,
        )

        self.embedding_model = EmbeddingModel(
            embedding_model_name
        )

        print("Loading cross-encoder reranker...")
        self.reranker = CrossEncoder(reranker_name)

        print("Loading indexed documents...")
        self.documents = self._load_documents()

        if not self.documents:
            raise ValueError("Qdrant collection contains no documents")

        self.doc_ids = list(self.documents.keys())

        self.corpus = [
            tokenize(self.documents[doc_id]["text"])
            for doc_id in self.doc_ids
        ]

        self.bm25 = BM25Okapi(self.corpus)

        print(f"Loaded {len(self.documents)} documents.")

    def _load_documents(self) -> dict:
        """Load all indexed chunks from persistent Qdrant storage."""

        documents = {}
        offset = None

        while True:
            points, next_offset = self.store.client.scroll(
                collection_name=self.store.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:
                if point.payload:
                    documents[str(point.id)] = point.payload

            if next_offset is None:
                break

            offset = next_offset

        return documents

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[RetrievedDocument]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("Retrieval limits must be positive")

        # 1. Dense retrieval
        query_vector = self.embedding_model.embed_query(query)

        dense_results = self.store.search(
            query_vector,
            limit=candidate_k,
        )

        dense_ranking = [
            str(result.id) for result in dense_results
        ]

        dense_scores = {
            str(result.id): float(result.score)
            for result in dense_results
        }

        # 2. BM25 retrieval
        query_tokens = tokenize(query)

        if not query_tokens:
            raise ValueError("Query contains no searchable tokens")

        bm25_scores_array = self.bm25.get_scores(query_tokens)

        bm25_ranking_indices = sorted(
            range(len(bm25_scores_array)),
            key=lambda i: bm25_scores_array[i],
            reverse=True,
        )[:candidate_k]

        bm25_ranking = [
            self.doc_ids[i] for i in bm25_ranking_indices
        ]

        bm25_scores = {
            self.doc_ids[i]: float(bm25_scores_array[i])
            for i in bm25_ranking_indices
        }

        # 3. Reciprocal Rank Fusion
        fused_scores = reciprocal_rank_fusion(
            [dense_ranking, bm25_ranking]
        )

        candidate_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True,
        )

        # 4. Cross-encoder reranking
        pairs = [
            (
                query,
                self.documents[doc_id]["text"],
            )
            for doc_id in candidate_ids
        ]

        rerank_scores = self.reranker.predict(
            pairs,
            show_progress_bar=False,
        )

        # 5. Sort by cross-encoder scores
        results = []

        for doc_id, rerank_score in zip(
            candidate_ids,
            rerank_scores,
        ):
            results.append(
                RetrievedDocument(
                    point_id=doc_id,
                    payload=self.documents[doc_id],
                    rrf_score=fused_scores[doc_id],
                    rerank_score=float(rerank_score),
                    dense_score=dense_scores.get(doc_id),
                    bm25_score=bm25_scores.get(doc_id, 0.0),
                )
            )

        results.sort(
            key=lambda result: result.rerank_score,
            reverse=True,
        )

        return results[:top_k]

    def close(self):
        self.store.close()
