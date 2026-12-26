# Data Directory

This directory stores the input financial documents used by FinDoc AI.

## Supported formats
- PDF — Annual reports and financial documents.
- XLSX / XLS — Financial spreadsheets.
- CSV — Structured financial datasets.

## Setup
Place your financial documents in this directory before running:

```bash
python -m src.index_documents
```

## Note
Actual financial documents, sample datasets and generated Qdrant database files are excluded from Git to keep the repository lightweight and avoid distributing source documents unnecessarily.