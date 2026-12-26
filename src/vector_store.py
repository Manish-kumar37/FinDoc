
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from qdrant_client import QdrantClient, models

from src.chunking import TextChunk


class VectorStore:
    def __init__(
        self,
        storage_path: str = "data/qdrant",
        collection_name: str = "findoc_chunks",
        vector_size: int = 384,
    ):
        self.collection_name = collection_name

        Path(storage_path).mkdir(parents=True, exist_ok=True)

        self.client = QdrantClient(path=storage_path)

        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

    def add_chunks(self, chunks: list[TextChunk], vectors):
        if len(chunks) != len(vectors):
            raise ValueError("Number of chunks and vectors must match")

        points = []

        for chunk, vector in zip(chunks, vectors):
            point_id = str(uuid5(NAMESPACE_URL, chunk.chunk_id))

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "source": chunk.source,
                        "page_number": chunk.page_number,
                        "sheet_name": chunk.sheet_name,
                        "row_number": chunk.row_number,
                        "text": chunk.text,
                    },
                )
            )

        if points:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )

    def search(self, query_vector, limit: int = 5):
        if limit <= 0:
            raise ValueError("Limit must be positive")

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist(),
            limit=limit,
            with_payload=True,
        )

        return results.points

    def close(self):
        self.client.close()
