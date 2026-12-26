
import numpy as np
import pytest

from src.chunking import TextChunk
from src.vector_store import VectorStore


def test_add_and_search_chunks(tmp_path):
    store = VectorStore(
        storage_path=str(tmp_path / "qdrant"),
        collection_name="test_collection",
        vector_size=3,
    )

    try:
        chunks = [
            TextChunk(
                chunk_id="report.pdf:p1:c0",
                source="report.pdf",
                page_number=1,
                text="Revenue increased by 15 percent.",
            ),
            TextChunk(
                chunk_id="report.pdf:p2:c1",
                source="report.pdf",
                page_number=2,
                text="The company expanded its workforce.",
            ),
        ]

        vectors = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float32)

        store.add_chunks(chunks, vectors)

        results = store.search(
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            limit=1,
        )

        assert len(results) == 1
        assert results[0].payload["source"] == "report.pdf"
        assert results[0].payload["page_number"] == 1
        assert "Revenue" in results[0].payload["text"]

    finally:
        store.close()


def test_mismatched_chunks_and_vectors(tmp_path):
    store = VectorStore(
        storage_path=str(tmp_path / "qdrant"),
        collection_name="test_collection",
        vector_size=3,
    )

    try:
        chunks = [
            TextChunk("c1", "report.pdf", 1, "Revenue increased.")
        ]

        vectors = np.array([], dtype=np.float32)

        with pytest.raises(ValueError, match="must match"):
            store.add_chunks(chunks, vectors)

    finally:
        store.close()


def test_invalid_search_limit(tmp_path):
    store = VectorStore(
        storage_path=str(tmp_path / "qdrant"),
        collection_name="test_collection",
        vector_size=3,
    )

    try:
        with pytest.raises(ValueError, match="positive"):
            store.search(np.array([1.0, 0.0, 0.0]), limit=0)
    finally:
        store.close()
