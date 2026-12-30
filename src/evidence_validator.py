
import re


class EvidenceValidator:

    def validate(self, query, retrieved_results):

        if not retrieved_results:
            return False, "No relevant evidence was retrieved."

        query_lower = query.lower()

        # Combine retrieved evidence
        evidence_text = " ".join(
            result.payload.get("text", "")
            for result in retrieved_results
        ).lower()

        # Normalize whitespace and financial year separators
        normalized_evidence = re.sub(
            r"\s+",
            " ",
            evidence_text
        )

        normalized_evidence = normalized_evidence.replace("–", "-")
        normalized_evidence = normalized_evidence.replace("‑", "-")

        # Check requested financial year
        year_match = re.search(
            r"\b(?:FY\s*)?(20\d{2})\s*[-–‑]\s*(\d{2}|\d{4})\b",
            query,
            re.IGNORECASE
        )

        if year_match:

            start_year = year_match.group(1)
            end_year = year_match.group(2)

            # Support both 2025-26 and 2025-2026
            short_year = f"{start_year}-{end_year[-2:]}"
            long_year = f"{start_year}-{start_year[:2]}{end_year[-2:]}"

            year_found = (
                short_year in normalized_evidence
                or long_year in normalized_evidence
            )

            if not year_found:
                return (
                    False,
                    "The requested financial year was not found "
                    "in the retrieved evidence."
                )

        # Check requested financial metric
        metrics = [
            "revenue",
            "ebitda",
            "pat",
            "profit",
            "cash flow",
            "net profit",
        ]

        requested_metrics = [
            metric for metric in metrics
            if re.search(
                rf"\b{re.escape(metric)}\b",
                query_lower
            )
        ]

        if requested_metrics:

            metric_found = any(
                re.search(
                    rf"\b{re.escape(metric)}\b",
                    normalized_evidence
                )
                for metric in requested_metrics
            )

            if not metric_found:
                return (
                    False,
                    "The requested financial metric was not found "
                    "in the retrieved evidence."
                )

        return True, "Evidence passed basic validation."
