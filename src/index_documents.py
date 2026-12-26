
from pathlib import Path

from src.loaders import load_document
from src.chunking import chunk_pages
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


DATA_DIR = Path("data")

SUPPORTED_EXTENSIONS = {".pdf", ".xlsx", ".xls", ".csv"}


def main():

    files = [
        path
        for path in DATA_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not files:
        raise FileNotFoundError(
            "No supported PDF, Excel or CSV files found in data/"
        )

    all_chunks = []

    for file_path in files:

        print(f"\nProcessing: {file_path.name}")

        documents = load_document(file_path)

        chunks = chunk_pages(documents)

        all_chunks.extend(chunks)

        print(f"Records extracted: {len(documents)}")
        print(f"Chunks created: {len(chunks)}")

    print("\nLoading embedding model...")

    embedding_model = EmbeddingModel()

    texts = [chunk.text for chunk in all_chunks]

    vectors = embedding_model.embed_texts(texts)

    print(f"Generated embeddings: {vectors.shape}")

    store = VectorStore()

    try:
        store.add_chunks(all_chunks, vectors)

        print(
            f"\nSuccessfully indexed "
            f"{len(all_chunks)} chunks."
        )

    finally:
        store.close()


if __name__ == "__main__":
    main()
