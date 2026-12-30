
import re
import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from qdrant_client import models
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase searchable tokens."""
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def normalize_entity(text: str) -> str:
    """Normalize an entity name for query matching."""
    return " ".join(tokenize(text))


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 60,
) -> dict[str, float]:
    """Combine rankings using Reciprocal Rank Fusion."""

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
    dense_score: Optional[float]
    bm25_score: float
    source_references: Optional[list[dict]] = None


def _canonical_evidence_text(text: str) -> str:
    """Conservatively normalize row-like evidence for cross-file deduplication."""
    value = (text or "").strip().lower()
    # Remove only common loader labels; retain the actual record content.
    value = re.sub(r"^(?:workbook|csv file|file|sheet|financial data|spreadsheet data|csv data)\s*:\s*[^\n]*\n", "", value)
    value = re.sub(r"\b(-?\d+\.0+)\b", lambda m: m.group(1).split(".")[0], value)
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^a-z0-9%.,()$+-]+", " ", value)
    return value.strip()


def _source_reference(payload: dict) -> dict:
    """Capture the original upload and its precise provenance."""
    return {
        "source": payload.get("source"),
        "document_id": payload.get("document_id"),
        "chunk_id": payload.get("chunk_id"),
        "page_number": payload.get("page_number"),
        "sheet_name": payload.get("sheet_name"),
        "row_number": payload.get("row_number"),
        "start_line": payload.get("start_line"),
        "end_line": payload.get("end_line"),
        "text": payload.get("text", ""),
    }


class HybridRetriever:
    """
    Tenant-scoped hybrid retrieval.

    Company identity comes exclusively from structured Qdrant metadata.
    """

    def __init__(
        self,
        *,
        tenant_id: str,
        storage_path: str = "data/qdrant",
        collection_name: str = "findoc_chunks_v2",
        embedding_model_name: str = (
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
        reranker_name: str = (
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),
    ):
        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id is required")

        self.tenant_id = tenant_id.strip()

        self.store = VectorStore(
            storage_path=storage_path,
            collection_name=collection_name,
        )

        self.embedding_model = EmbeddingModel(
            embedding_model_name
        )

        print("Loading cross-encoder reranker...")
        self.reranker = CrossEncoder(reranker_name)

        print(
            f"Loading documents for tenant: {self.tenant_id}"
        )

        self.documents = self._load_documents()

        self.doc_ids = list(self.documents.keys())

        self.corpus = [
            tokenize(self.documents[doc_id].get("text", ""))
            for doc_id in self.doc_ids
        ]

        self.bm25 = BM25Okapi(self.corpus) if self.corpus else None

        self.companies = sorted({
            payload["company"].strip()
            for payload in self.documents.values()
            if isinstance(payload.get("company"), str)
            and payload["company"].strip()
        })

        print(f"Loaded {len(self.documents)} tenant documents.")
        print(f"Companies available: {self.companies}")

    def _load_documents(self) -> dict:
        """Load only chunks belonging to the active tenant."""

        documents = {}
        offset = None

        tenant_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="tenant_id",
                    match=models.MatchValue(
                        value=self.tenant_id
                    ),
                )
            ]
        )

        while True:
            points, next_offset = self.store.client.scroll(
                collection_name=self.store.collection_name,
                scroll_filter=tenant_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:
                if not point.payload:
                    continue

                # Defensive check in addition to the Qdrant filter.
                if point.payload.get("tenant_id") != self.tenant_id:
                    continue

                documents[str(point.id)] = point.payload

            if next_offset is None:
                break

            offset = next_offset

        return documents

    def _detect_companies(self, query: str) -> list[str]:
        """
        Detect companies using names present in this tenant's metadata.

        This does not infer company ownership from document text.
        """

        normalized_query = normalize_entity(query)
        matches = []

        for company in self.companies:
            normalized_company = normalize_entity(company)

            if not normalized_company:
                continue

            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(normalized_company)
                + r"(?![a-z0-9])"
            )

            if re.search(pattern, normalized_query):
                matches.append(company)

        # Prefer longer names when one company name contains another.
        matches.sort(
            key=lambda value: len(normalize_entity(value)),
            reverse=True,
        )

        selected = []

        for company in matches:
            normalized = normalize_entity(company)

            if any(
                normalized in normalize_entity(existing)
                for existing in selected
            ):
                continue

            selected.append(company)

        return selected

    def _dense_search(
        self,
        query_vector,
        candidate_k: int,
        company: str | None = None,
    ):
        """
        Tenant-scoped vector search.

        For company searches, include:
        - Documents tagged with the requested company.
        - Documents without company metadata.

        Explicitly different company metadata is excluded.
        """

        tenant_conditions = [
            models.FieldCondition(
                key="tenant_id",
                match=models.MatchValue(value=self.tenant_id),
            )
        ]

        if company is None:
            search_filter = models.Filter(must=tenant_conditions)
        else:
            # Filter at the vector database instead of over-fetching and
            # discarding unrelated companies in application memory. This
            # keeps company retrieval efficient as the tenant corpus grows,
            # while retaining documents whose company metadata is absent.
            search_filter = models.Filter(
                must=tenant_conditions,
                should=[
                    models.FieldCondition(
                        key="company",
                        match=models.MatchValue(value=company),
                    ),
                    models.FieldCondition(
                        key="company",
                        match=models.MatchValue(value=""),
                    ),
                    models.IsEmptyCondition(
                        is_empty=models.PayloadField(key="company")
                    ),
                ],
            )

        results = self.store.client.query_points(
            collection_name=self.store.collection_name,
            query=query_vector.tolist(),
            query_filter=search_filter,
            limit=candidate_k,
            with_payload=True,
        ).points

        eligible = []

        for result in results:
            payload = result.payload or {}

            if payload.get("tenant_id") != self.tenant_id:
                continue

            document_company = payload.get("company")

            if company is not None and document_company not in (None, "", company):
                continue

            eligible.append(result)

            if len(eligible) >= candidate_k:
                break

        return eligible

    def _bm25_search(
        self,
        query_tokens: list[str],
        candidate_k: int,
        company: str | None = None,
    ):
        """Perform BM25 retrieval over eligible tenant documents."""

        if self.bm25 is None:
            return [], {}

        scores = self.bm25.get_scores(query_tokens)

        eligible_indices = [
            index
            for index, doc_id in enumerate(self.doc_ids)
            if (
                company is None
                or self.documents[doc_id].get("company") in (None, "", company)
            )
            and self.documents[doc_id].get("tenant_id") == self.tenant_id
        ]

        ranked_indices = sorted(
            eligible_indices,
            key=lambda index: float(scores[index]),
            reverse=True,
        )[:candidate_k]

        ranking = [
            self.doc_ids[index]
            for index in ranked_indices
        ]

        score_map = {
            self.doc_ids[index]: float(scores[index])
            for index in ranked_indices
        }

        return ranking, score_map

    def _search_scope(
        self,
        query: str,
        query_vector,
        query_tokens: list[str],
        *,
        company: str | None,
        candidate_k: int,
    ) -> list[RetrievedDocument]:
        """Retrieve and rerank evidence within one metadata scope."""

        dense_results = self._dense_search(
            query_vector=query_vector,
            candidate_k=candidate_k,
            company=company,
        )

        dense_ranking = [
            str(result.id)
            for result in dense_results
        ]

        dense_scores = {
            str(result.id): float(result.score)
            for result in dense_results
        }

        bm25_ranking, bm25_scores = self._bm25_search(
            query_tokens=query_tokens,
            candidate_k=candidate_k,
            company=company,
        )

        fused_scores = reciprocal_rank_fusion(
            [dense_ranking, bm25_ranking]
        )

        candidate_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True,
        )

        if not candidate_ids:
            return []

        pairs = [
            (
                query,
                self.documents[doc_id].get("text", ""),
            )
            for doc_id in candidate_ids
        ]

        rerank_scores = self.reranker.predict(
            pairs,
            show_progress_bar=False,
        )

        results = []

        for doc_id, rerank_score in zip(
            candidate_ids,
            rerank_scores,
        ):
            payload = self.documents[doc_id]

            if payload.get("tenant_id") != self.tenant_id:
                continue

            if (
                company is not None
                and payload.get("company") not in (None, "", company)
            ):
                continue

            results.append(
                RetrievedDocument(
                    point_id=doc_id,
                    payload=payload,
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

        return results

    @staticmethod
    def _consolidate_equivalent_results(
        results: list[RetrievedDocument], top_k: int
    ) -> list[RetrievedDocument]:
        """Group identical evidence across uploads without losing source citations.

        Same-document repeated chunks are not collapsed. Only equivalent content
        from distinct document IDs is grouped.
        """
        grouped = {}
        output = []

        for result in results:
            payload = result.payload or {}
            canonical = _canonical_evidence_text(payload.get("text", ""))
            document_id = payload.get("document_id")
            if not canonical or not document_id:
                output.append(result)
                continue

            key = canonical
            existing = grouped.get(key)
            if existing is None:
                result.source_references = [_source_reference(payload)]
                grouped[key] = (result, {str(document_id)})
                output.append(result)
                continue

            primary, document_ids = existing
            if str(document_id) == str(primary.payload.get("document_id")) or str(document_id) in document_ids:
                output.append(result)
                continue

            primary.source_references.append(_source_reference(payload))
            document_ids.add(str(document_id))

        return output[:top_k]

    def _balanced_merge(
        self,
        company_results: dict[str, list[RetrievedDocument]],
        top_k: int,
    ) -> list[RetrievedDocument]:
        """Interleave company rankings to preserve representation."""

        companies = list(company_results)

        merged = []
        seen = set()
        rank = 0

        while len(merged) < top_k:
            added = False

            for company in companies:
                results = company_results[company]

                if rank >= len(results):
                    continue

                result = results[rank]

                if result.point_id in seen:
                    continue

                merged.append(result)
                seen.add(result.point_id)
                added = True

                if len(merged) >= top_k:
                    break

            if not added:
                break

            rank += 1

        return merged

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[RetrievedDocument]:
        """Search tenant documents, balancing explicit company comparisons."""

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("Retrieval limits must be positive")

        if not self.documents:
            print("No documents found for this tenant.")
            return []

        query = query.strip()
        query_tokens = tokenize(query)

        if not query_tokens:
            raise ValueError("Query contains no searchable tokens")

        companies = self._detect_companies(query)

        print("\nStarting tenant-scoped hybrid retrieval...")
        print(f"Tenant: {self.tenant_id}")
        print(f"Detected companies: {companies or 'None'}")

        query_vector = self.embedding_model.embed_query(query)

        if not companies:
            results = self._search_scope(
                query,
                query_vector,
                query_tokens,
                company=None,
                candidate_k=candidate_k,
            )

            return self._consolidate_equivalent_results(results, top_k)

        if len(companies) > top_k:
            raise ValueError(
                f"top_k must be at least {len(companies)} "
                "to represent every company in a comparison."
            )

        company_results = {}

        for company in companies:
            print(f"Retrieving evidence for: {company}")

            company_results[company] = self._search_scope(
                query,
                query_vector,
                query_tokens,
                company=company,
                candidate_k=candidate_k,
            )

            print(
                f"  Retrieved {len(company_results[company])} "
                "reranked candidates"
            )

        merged = self._balanced_merge(
            company_results,
            top_k=max(top_k, candidate_k),
        )
        return self._consolidate_equivalent_results(merged, top_k)

    def close(self):
        """Release the Qdrant database lock."""
        self.store.close()
