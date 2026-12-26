
import pandas as pd

from src.loaders.excel_loader import extract_excel


def test_excel_loader(tmp_path):

    file_path = tmp_path / "financials.xlsx"

    df = pd.DataFrame({
        "Company": ["Reliance", "TCS"],
        "Revenue": [1000, 800],
        "EBITDA": [200, 150],
    })

    df.to_excel(
        file_path,
        sheet_name="Financials",
        index=False,
    )

    documents = extract_excel(file_path)

    assert len(documents) == 2
    assert documents[0].sheet_name == "Financials"
    assert documents[0].row_number == 2
    assert "Reliance" in documents[0].text
    assert "Revenue: 1000" in documents[0].text
