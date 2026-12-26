
from src.ingestion import extract_pdf

pages = extract_pdf("data/reliance_annual_report.pdf")

for page in pages:
    if page.page_number == 5:
        print("=" * 80)
        print("PAGE 5 CONTENT")
        print("=" * 80)
        print(page.text)
        break
