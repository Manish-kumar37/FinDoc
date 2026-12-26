
from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingModel:
    """Generate semantic embeddings for documents and queries."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("Texts cannot be empty")

        if any(not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty strings")

        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return vectors.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        return self.embed_texts([query])[0]
