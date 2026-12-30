
import tempfile
from pathlib import Path

from src.loaders import load_document


def main():
    test_files = {
        "lambda_function.py": (
            "def lambda_handler(event, context):\n"
            "    return {'statusCode': 200}\n"
        ),
        "query.sql": (
            "SELECT customer_id, amount\n"
            "FROM transactions;\n"
        ),
        "config.yaml": (
            "service: payment-api\n"
            "runtime: python3.12\n"
        ),
        "readme.md": "# Project Documentation\n",
        "notes.txt": "Universal document intelligence.\n",
        "data.json": '{"name": "FinDoc AI"}\n',
    }

    with tempfile.TemporaryDirectory() as temp_dir:
        for filename, content in test_files.items():
            file_path = Path(temp_dir) / filename
            file_path.write_text(content, encoding="utf-8")

            pages = load_document(
                file_path,
                tenant_id="dispatch-test",
            )

            assert pages, f"No content extracted from {filename}"
            assert pages[0].tenant_id == "dispatch-test"
            assert pages[0].source == filename

            print(f"PASS: {filename} dispatched correctly.")

    print("\nAll dispatcher tests passed.")


if __name__ == "__main__":
    main()
