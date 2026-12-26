# FinDoc AI — Financial Research Copilot

An AI-powered financial research assistant built using Retrieval-Augmented Generation (RAG). FinDoc AI allows users to query financial information from annual reports, Excel workbooks and CSV files using natural language.

It combines semantic search, keyword retrieval, reranking and LLM-based answer generation to provide evidence-backed financial answers with source citations.

## Features

- **Multi-format ingestion:** Supports PDF, XLSX, XLS and CSV documents.
- **Document processing:** Extracts, cleans and chunks financial information while preserving source metadata.
- **Semantic search:** Uses Sentence Transformers to generate document embeddings.
- **Vector database:** Stores and retrieves document embeddings using Qdrant.
- **Hybrid retrieval:** Combines dense vector search and BM25 keyword search.
- **Reciprocal Rank Fusion:** Combines retrieval rankings.
- **Cross-encoder reranking:** Reorders retrieved evidence based on relevance.
- **AI-powered answers:** Uses Groq API with GPT-OSS-120B for natural-language responses.
- **Source citations:** References PDF pages and spreadsheet sheet/row locations.
- **Evidence validation:** Performs basic checks for company, financial metric and reporting period.

## Architecture

Financial Documents (PDF / Excel / CSV)  
↓  
Document Ingestion and Text Extraction  
↓  
Text Chunking  
↓  
Sentence Transformer Embeddings  
↓  
Qdrant Vector Database  
↓  
Hybrid Retrieval (Dense Search + BM25)  
↓  
Reciprocal Rank Fusion  
↓  
Cross-Encoder Reranking  
↓  
Evidence Validation  
↓  
Groq LLM Answer Generation  
↓  
Grounded Financial Answers with Citations

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Document Processing | PyMuPDF, Pandas, OpenPyXL, xlrd |
| Embeddings | Sentence Transformers |
| Vector Database | Qdrant |
| Retrieval | BM25, Dense Search, RRF |
| Reranking | Cross-Encoder |
| LLM | Groq API, GPT-OSS-120B |
| Testing | Pytest |
| Configuration | python-dotenv |

## Project Structure

```text
FinDoc/
│
├── data/
│   ├── README.md
│   └── (Add your financial documents here)
│
├── src/
│   ├── loaders/
│   │   ├── __init__.py
│   │   ├── excel_loader.py
│   │   └── csv_loader.py
│   │
│   ├── ingestion.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── index_documents.py
│   ├── retrieval.py
│   ├── hybrid_search.py
│   ├── search_documents.py
│   ├── answer_generator.py
│   ├── evidence_validator.py
│   ├── test_answer_generator.py
│   └── evaluation.py
│
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Manish-kumar37/FinDoc.git
cd FinDoc
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the Groq API

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL_ID=openai/gpt-oss-120b
```

Get an API key from:

https://console.groq.com/keys

Never commit your `.env` file or expose your API key.

### 5. Add financial documents

Place your own financial documents inside the `data/` directory.

Supported formats:

- `.pdf`
- `.xlsx`
- `.xls`
- `.csv`

Example:

```text
data/
├── annual_report.pdf
├── financial_data.xlsx
└── company_financials.csv
```

The repository does not include the original financial documents or a prebuilt vector database.

### 6. Index the documents

Run:

```bash
python -m src.index_documents
```

This process extracts the documents, creates chunks, generates embeddings and stores them in the local Qdrant database.

The database is created under:

```text
data/qdrant/
```

Wait until indexing completes successfully.

### 7. Start FinDoc AI

Run:

```bash
python -m src.test_answer_generator
```

You can now ask questions about your indexed financial documents.

Example queries:

```text
What is the company's EBITDA?

What was Reliance's EBITDA in FY 2025-26?

What is the revenue of TCS?

What are the financial highlights of the annual report?
```

Type `exit` to close the application.

## Additional Commands

Run hybrid retrieval independently:

```bash
python -m src.hybrid_search
```

Run the test suite:

```bash
python -m pytest
```

## Security and Data Management

- API credentials are stored in `.env` and excluded from Git.
- Financial source documents are not included in the repository.
- Qdrant database files are generated locally.
- Each user builds their own document index.

## Current Development Status

- [x] Multi-format document ingestion
- [x] Text chunking and metadata preservation
- [x] Semantic embeddings
- [x] Qdrant vector storage
- [x] Hybrid retrieval using BM25 and dense search
- [x] Reciprocal Rank Fusion
- [x] Cross-encoder reranking
- [x] LLM-based answer generation
- [x] Basic evidence validation
- [x] Source citations
- [ ] Advanced retrieval and answer evaluation
- [ ] FastAPI backend
- [ ] Interactive frontend
- [ ] Docker containerization
- [ ] Cloud deployment

## Author

**Manish Kumar**

B.Tech — Computer Science and Engineering

GitHub: https://github.com/Manish-kumar37

---

*FinDoc AI is an educational and portfolio project. Generated answers should be checked against the cited source documents before being used for financial decisions.*