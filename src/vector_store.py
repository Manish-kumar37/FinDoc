
from pathlib import Path

from qdrant_client import QdrantClient, models

from src.chunking import TextChunk


class VectorStore:
    """Persistent Qdrant storage with tenant-aware metadata."""

    def __init__(
        self,
        storage_path: str = "data/qdrant",
        collection_name: str = "findoc_chunks",
        vector_size: int = 384,
    ):
        self.collection_name = collection_name

        Path(storage_path).mkdir(
            parents=True,
            exist_ok=True,
        )

        self.client = QdrantClient(path=storage_path)

        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

        self._ensure_payload_indexes()

    def _ensure_payload_indexes(self):
        indexes = {
            "tenant_id": models.PayloadSchemaType.KEYWORD,
            "document_id": models.PayloadSchemaType.KEYWORD,
            "company": models.PayloadSchemaType.KEYWORD,
            "fiscal_period": models.PayloadSchemaType.KEYWORD,
        }

        for field_name, schema in indexes.items():
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=schema,
                wait=True,
            )

    def add_chunks(self, chunks: list[TextChunk], vectors):
        if len(chunks) != len(vectors):
            raise ValueError(
                "Number of chunks and vectors must match"
            )

        points = []

        for chunk, vector in zip(chunks, vectors):
            if not chunk.tenant_id or not chunk.document_id:
                raise ValueError(
                    "Every chunk must have tenant_id and document_id"
                )

            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector=vector.tolist(),
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "tenant_id": chunk.tenant_id,
                        "document_id": chunk.document_id,
                        "company": chunk.company,
                        "fiscal_period": chunk.fiscal_period,
                        "source": chunk.source,
                        "page_number": chunk.page_number,
                        "sheet_name": chunk.sheet_name,
                        "row_number": chunk.row_number,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "text": chunk.text,
                    },
                )
            )

        if points:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )

    def search(
        self,
        query_vector,
        limit: int = 5,
        *,
        tenant_id: str,
        company: str | None = None,
        document_id: str | None = None,
    ):
        if limit <= 0:
            raise ValueError("Limit must be positive")

        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id is required")

        conditions = [
            models.FieldCondition(
                key="tenant_id",
                match=models.MatchValue(value=tenant_id),
            )
        ]

        if company:
            conditions.append(
                models.FieldCondition(
                    key="company",
                    match=models.MatchValue(value=company),
                )
            )

        if document_id:
            conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist(),
            query_filter=models.Filter(
                must=conditions
            ),
            limit=limit,
            with_payload=True,
        )

        return results.points

    def close(self):
        self.client.close()
