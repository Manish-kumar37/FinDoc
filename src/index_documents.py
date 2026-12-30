
from pathlib import Path

from src.loaders import load_document
from src.chunking import chunk_pages
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


DATA_DIR = Path("data")
TENANT_ID = "local"

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".xlsx",
    ".xls",
    ".csv",
}


def main():
    files = sorted(
        path
        for path in DATA_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        raise FileNotFoundError(
            "No supported PDF, Excel or CSV files found in data/"
        )

    all_chunks = []

    for file_path in files:
        print(f"\nProcessing: {file_path.name}")

        documents = load_document(
            file_path,
            tenant_id=TENANT_ID,
        )

        chunks = chunk_pages(documents)
        all_chunks.extend(chunks)

        companies = sorted({
            record.company
            for record in documents
            if record.company
        })

        print(f"Records extracted: {len(documents)}")
        print(f"Chunks created: {len(chunks)}")
        print(f"Document ID: {documents[0].document_id}")
        print(f"Tenant ID: {TENANT_ID}")
        print(f"Companies detected: {companies or 'Not specified'}")

    print(f"\nTotal chunks: {len(all_chunks)}")
    print("Loading embedding model...")

    embedding_model = EmbeddingModel()
    texts = [chunk.text for chunk in all_chunks]
    vectors = embedding_model.embed_texts(texts)

    print(f"Generated embeddings: {vectors.shape}")

    store = VectorStore(
        collection_name="findoc_chunks_v2"
    )

    try:
        store.add_chunks(all_chunks, vectors)
        print(
            f"\nSuccessfully indexed {len(all_chunks)} chunks."
        )
    finally:
        store.close()


if __name__ == "__main__":
    main()
