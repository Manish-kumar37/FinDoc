
# FinDoc AI

A financial research copilot built using Retrieval-Augmented
Generation (RAG).

## Current Features
- PDF text extraction with page metadata
- Character-based chunking with overlap
- Automated tests for ingestion and chunking

## Setup

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m pytest -v
```

## Roadmap
- Embeddings and vector search
- Hybrid retrieval and reranking
- LLM-generated answers with citations
- RAG evaluation and benchmarking
- FastAPI, UI, Docker and deployment

## Baseline Retrieval Evaluation

Embedding Model:
all-MiniLM-L6-v2

Vector Database:
Qdrant

Indexed Documents:
1 Reliance Annual Report

Total Chunks:
1525

Vector Dimensions:
384

Observations:
- Revenue growth query retrieved relevant evidence.
- Relevant revenue passage appeared at rank 4.
- Financial highlights query returned partially relevant results.
- Dense retrieval requires improvement.

Next:
Implement BM25 + Dense Hybrid Retrieval with RRF.# FinDoc
