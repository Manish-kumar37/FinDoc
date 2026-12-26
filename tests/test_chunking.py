
import pytest

from src.chunking import chunk_pages
from src.ingestion import DocumentPage


def test_chunking_preserves_metadata():
    page = DocumentPage(
        source="report.pdf",
        page_number=3,
        text="A" * 1000,
    )

    chunks = chunk_pages([page], chunk_size=400, overlap=100)

    assert len(chunks) == 4
    assert all(c.source == "report.pdf" for c in chunks)
    assert all(c.page_number == 3 for c in chunks)
    assert all(len(c.text) <= 400 for c in chunks)


def test_chunk_overlap():
    page = DocumentPage(
        source="report.pdf",
        page_number=1,
        text="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    )

    chunks = chunk_pages([page], chunk_size=10, overlap=3)

    assert chunks[0].text == "ABCDEFGHIJ"
    assert chunks[1].text == "HIJKLMNOPQ"


def test_empty_page_produces_no_chunks():
    page = DocumentPage("report.pdf", 1, "   ")

    assert chunk_pages([page]) == []


@pytest.mark.parametrize(
    "size, overlap",
    [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)],
)
def test_invalid_chunk_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages(
            [DocumentPage("report.pdf", 1, "some text")],
            chunk_size=size,
            overlap=overlap,
        )

def test_chunking_preserves_word_boundaries():
    page = DocumentPage(
        source="report.pdf",
        page_number=2,
        text=("financial development and market position " * 40),
    )

    chunks = chunk_pages(
        [page],
        chunk_size=100,
        overlap=20,
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert not chunk.text.startswith(" ")
        assert not chunk.text.endswith(" ")
