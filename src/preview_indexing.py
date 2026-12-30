
from pathlib import Path
from collections import Counter

import numpy as np

from src.loaders import load_document
from src.chunking import chunk_pages
from src.embeddings import EmbeddingModel


DATA_DIR = Path("data")
TENANT_ID = "local"

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".xlsx",
    ".xls",
    ".csv",
    ".py",
    ".sql",
    ".json",
    ".yaml",
    ".yml",
    ".md",
    ".txt",
}



def discover_files():
    """Find supported user documents, excluding internal project files."""

    excluded_root_files = {
        "readme.md",
        "evaluation_questions.json",
    }

    files = []

    for path in DATA_DIR.rglob("*"):
        if not path.is_file():
            continue

        relative_path = path.relative_to(DATA_DIR)

        # Never process files inside Qdrant storage.
        if "qdrant" in relative_path.parts:
            continue

        # Exclude only internal files at the data root.
        if len(relative_path.parts) == 1:
            if path.name.lower() in excluded_root_files:
                continue

        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)

    return sorted(files)



def validate_chunks(chunks):
    """Validate identity, provenance and chunk uniqueness."""

    chunk_ids = set()

    for chunk in chunks:
        assert chunk.tenant_id == TENANT_ID
        assert chunk.document_id
        assert chunk.chunk_id
        assert chunk.text.strip()

        if chunk.chunk_id in chunk_ids:
            raise ValueError(
                f"Duplicate chunk ID: {chunk.chunk_id}"
            )

        chunk_ids.add(chunk.chunk_id)

        if chunk.page_number is not None:
            assert chunk.page_number >= 1

        if chunk.sheet_name is not None:
            assert chunk.row_number is not None

        if chunk.start_line is not None:
            assert chunk.end_line is not None
            assert chunk.start_line <= chunk.end_line

    return True


def main():
    print("=" * 60)
    print("FINDOC AI - SAFE INDEXING PREVIEW")
    print("=" * 60)

    files = discover_files()

    if not files:
        raise FileNotFoundError(
            "No supported documents found in data/"
        )

    print(f"\nFiles discovered: {len(files)}")

    all_chunks = []
    document_count = 0
    format_counts = Counter()

    for file_path in files:
        print(f"\nProcessing: {file_path.name}")

        documents = load_document(
            file_path,
            tenant_id=TENANT_ID,
        )

        chunks = chunk_pages(documents)

        if not chunks:
            raise ValueError(
                f"No chunks generated for {file_path.name}"
            )

        all_chunks.extend(chunks)
        document_count += 1
        format_counts[file_path.suffix.lower()] += 1

        print(f"Records extracted: {len(documents)}")
        print(f"Chunks generated: {len(chunks)}")
        print(f"Document ID: {documents[0].document_id}")

    print("\n" + "=" * 60)
    print("VALIDATING CHUNKS")
    print("=" * 60)

    validate_chunks(all_chunks)

    print("PASS: Tenant identity")
    print("PASS: Document identity")
    print("PASS: Chunk identity")
    print("PASS: Source provenance")
    print("PASS: No duplicate chunk IDs")

    print("\n" + "=" * 60)
    print("GENERATING EMBEDDINGS")
    print("=" * 60)

    embedding_model = EmbeddingModel()

    texts = [chunk.text for chunk in all_chunks]
    vectors = embedding_model.embed_texts(texts)

    assert vectors.shape == (len(all_chunks), 384)
    assert np.isfinite(vectors).all()

    norms = np.linalg.norm(vectors, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-4)

    print(f"Embedding shape: {vectors.shape}")
    print("PASS: 384-dimensional embeddings")
    print("PASS: All embedding values are finite")
    print("PASS: Embeddings are normalized")

    print("\n" + "=" * 60)
    print("PREVIEW SUMMARY")
    print("=" * 60)

    print(f"Documents processed: {document_count}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Embedding dimensions: {vectors.shape[1]}")

    print("\nFormats discovered:")

    for extension, count in sorted(format_counts.items()):
        print(f"{extension}: {count}")

    print("\nDRY RUN COMPLETE.")
    print("No data was written to Qdrant.")


if __name__ == "__main__":
    main()
