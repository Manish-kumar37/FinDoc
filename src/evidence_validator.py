
import re

class EvidenceValidator:

    def validate(self, query, retrieved_results):
        if not retrieved_results:
            return False, "No relevant evidence was retrieved."

        query_lower = query.lower()

        evidence_text = " ".join(
            result.payload.get("text", "")
            for result in retrieved_results
        ).lower()

        
       
        # Check whether a specific financial year is requested
        year_match = re.search(
            r"\b(?:FY\s*)?(20\d{2})\s*[-–]\s*(\d{2}|\d{4})\b",
            query,
            re.IGNORECASE
        )

        if year_match:
            start_year = year_match.group(1)
            end_year = year_match.group(2)

            # Keep both short and long year formats
            short_year = start_year + "-" + end_year[-2:]
            long_year = start_year + "-" + start_year[:2] + end_year[-2:]

            # Normalize whitespace and separators
            normalized_evidence = re.sub(
                r"\s+",
                " ",
                evidence_text.lower()
            )

            normalized_evidence = normalized_evidence.replace("–", "-")

            year_found = (
                short_year.lower() in normalized_evidence
                or long_year.lower() in normalized_evidence
            )

            if not year_found:
                return (
                    False,
                    "The requested financial year was not found "
                    "in the retrieved evidence."
                )



        # Check whether requested metric appears in evidence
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
                metric in evidence_text
                for metric in requested_metrics
            )

            if not metric_found:
                return (
                    False,
                    "The requested financial metric was not found "
                    "in the retrieved evidence."
                )

        # Check whether a specific financial year is requested
        year_match = re.search(
            r"\b(?:FY\s*)?(20\d{2})[-–](\d{2}|\d{4})\b",
            query,
            re.IGNORECASE
        )

        if year_match:
            start_year = year_match.group(1)
            end_year = year_match.group(2)

            if len(end_year) == 2:
                end_year = start_year[:2] + end_year

            year_variants = [
                f"fy {start_year}-{end_year}",
                f"fy {start_year}–{end_year}",
                f"{start_year}-{end_year}",
                f"{start_year}–{end_year}",
            ]

            year_found = any(
                variant.lower() in evidence_text
                for variant in year_variants
            )

            if not year_found:
                return (
                    False,
                    "The requested financial year was not found "
                    "in the retrieved evidence."
                )

        return True, "Evidence passed basic validation."
