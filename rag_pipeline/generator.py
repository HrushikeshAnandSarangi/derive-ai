"""Stage 3: Grounded answer generation using top-chunk verbatim return (Option 3B)."""

from __future__ import annotations

from typing import Any, Dict, List

FALLBACK_ANSWER = "INSUFFICIENT_EVIDENCE"
DEFAULT_MIN_CONFIDENCE = 0.35
DEFAULT_MIN_COVERAGE = 0.30
DEFAULT_MIN_MATCHED_TERMS = 2


def select_answer_from_retrieval(
    retrieval_entry: Dict[str, Any],
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    min_matched_terms: int = DEFAULT_MIN_MATCHED_TERMS,
) -> Dict[str, Any]:
    """Generate a grounded answer from the top retrieved chunk, or fallback if weak."""
    query_id = retrieval_entry["query_id"]
    question = retrieval_entry["question"]
    results: List[Dict[str, Any]] = retrieval_entry.get("results", [])
    retrieved_doc_ids = [item["doc_id"] for item in results]

    if not results:
        return {
            "query_id": query_id,
            "question": question,
            "retrieved_doc_ids": retrieved_doc_ids,
            "answer": FALLBACK_ANSWER,
            "citations": [],
            "used_fallback": True,
        }

    top_result = results[0]
    chunk_text = str(top_result.get("chunk_text", "")).strip()
    confidence = float(top_result.get("confidence", 0.0))
    coverage = float(top_result.get("query_coverage", 0.0))
    matched_count = len(top_result.get("matched_terms", []))

    if (
        not chunk_text
        or confidence < min_confidence
        or coverage < min_coverage
        or matched_count < min_matched_terms
    ):
        return {
            "query_id": query_id,
            "question": question,
            "retrieved_doc_ids": retrieved_doc_ids,
            "answer": FALLBACK_ANSWER,
            "citations": [],
            "used_fallback": True,
        }

    return {
        "query_id": query_id,
        "question": question,
        "retrieved_doc_ids": retrieved_doc_ids,
        "answer": chunk_text,
        "citations": [top_result["doc_id"]],
        "used_fallback": False,
    }


def generate_answers(
    retrieval_results: List[Dict[str, Any]],
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    min_matched_terms: int = DEFAULT_MIN_MATCHED_TERMS,
) -> List[Dict[str, Any]]:
    """Generate draft grounded answer records for every query."""
    return [
        select_answer_from_retrieval(
            entry,
            min_confidence=min_confidence,
            min_coverage=min_coverage,
            min_matched_terms=min_matched_terms,
        )
        for entry in retrieval_results
    ]
