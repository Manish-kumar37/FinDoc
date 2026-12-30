import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).parent

# Stub heavyweight project dependencies: these tests target pure retrieval/citation logic.
qdrant = types.ModuleType('qdrant_client')
qdrant.models = types.SimpleNamespace()
sys.modules['qdrant_client'] = qdrant
bm25 = types.ModuleType('rank_bm25')
bm25.BM25Okapi = object
sys.modules['rank_bm25'] = bm25
st = types.ModuleType('sentence_transformers')
st.CrossEncoder = object
sys.modules['sentence_transformers'] = st
src = types.ModuleType('src')
sys.modules.setdefault('src', src)
emb = types.ModuleType('src.embeddings'); emb.EmbeddingModel = object
vec = types.ModuleType('src.vector_store'); vec.VectorStore = object
sys.modules['src.embeddings'] = emb; sys.modules['src.vector_store'] = vec

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

retrieval = load(
    'retrieval_under_test',
    ROOT.parent / 'src' / 'retrieval.py'
)

# Groq is only needed when constructing a live client.
groq = types.ModuleType('groq'); groq.Groq = object
sys.modules['groq'] = groq
answer = load('answer_under_test', ROOT.parent / 'src' / 'answer_generator.py')


def result(pid, doc, source, text, **extra):
    payload = {'document_id': doc, 'tenant_id': 'tenant-a', 'source': source, 'text': text, **extra}
    return retrieval.RetrievedDocument(pid, payload, 0.01, 2.0, 0.5, 0.2)


def test_equivalent_csv_excel_keeps_both_sources():
    a = result('1', 'doc-csv', 'facts.csv', 'Company: TCS | EBITDA: 60000')
    b = result('2', 'doc-xlsx', 'facts.xlsx', 'Company: TCS | EBITDA: 60000')
    merged = retrieval.HybridRetriever._consolidate_equivalent_results([a, b], 5)
    assert len(merged) == 1
    assert {r['source'] for r in merged[0].source_references} == {'facts.csv', 'facts.xlsx'}


def test_same_document_chunks_are_not_collapsed():
    a = result('1', 'doc-csv', 'facts.csv', 'TCS EBITDA 60000')
    b = result('2', 'doc-csv', 'facts.csv', 'TCS EBITDA 60000')
    assert len(retrieval.HybridRetriever._consolidate_equivalent_results([a, b], 5)) == 2


def test_different_values_are_not_collapsed():
    a = result('1', 'doc-csv', 'facts.csv', 'TCS EBITDA 60000')
    b = result('2', 'doc-xlsx', 'facts.xlsx', 'TCS EBITDA 65000')
    assert len(retrieval.HybridRetriever._consolidate_equivalent_results([a, b], 5)) == 2


def test_code_line_range_citation():
    ref = {'start_line': 12, 'end_line': 28}
    assert answer.AnswerGenerator._format_location(ref) == 'Lines 12-28'


def test_pdf_and_spreadsheet_locations():
    fmt = answer.AnswerGenerator._format_location
    assert fmt({'page_number': 7}) == 'PDF page 7'
    assert fmt({'sheet_name': 'P&L', 'row_number': 14}) == "Sheet 'P&L', row 14"


def test_answer_evidence_retains_every_reference():
    item = result('1', 'doc-csv', 'facts.csv', 'TCS EBITDA 60000')
    item.source_references = [
        {'source': 'facts.csv', 'document_id': 'doc-csv', 'row_number': 2, 'text': 'TCS EBITDA 60000'},
        {'source': 'facts.xlsx', 'document_id': 'doc-xlsx', 'sheet_name': 'P&L', 'row_number': 2, 'text': 'TCS EBITDA 60000'},
    ]
    formatted = answer.AnswerGenerator._format_evidence(item, 1)
    assert [r['source'] for r in formatted['source_references']] == ['facts.csv', 'facts.xlsx']
    assert formatted['source_references'][1]['location'] == "Sheet 'P&L', row 2"
