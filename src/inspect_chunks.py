
from src.ingestion import extract_pdf
from src.chunking import chunk_pages

PDF_PATH = "data/reliance_annual_report.pdf"

pages = extract_pdf(PDF_PATH)
chunks = chunk_pages(pages)

print(f"Total chunks: {len(chunks)}")

print("\n" + "=" * 80)
print("CHUNKS GENERATED FROM PDF PAGE 5")
print("=" * 80)

page5_chunks = [
    chunk for chunk in chunks
    if chunk.page_number == 5
]

for index, chunk in enumerate(page5_chunks, start=1):
    print(f"\nCHUNK {index}")
    print(f"Chunk ID: {chunk.chunk_id}")
    print(f"Characters: {len(chunk.text)}")
    print("-" * 60)
    print(chunk.text)
