"""Stage 4: Answer validation gate and fallback enforcement (Option 4B)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from rag_pipeline.generator import FALLBACK_ANSWER
from rag_pipeline.tokenizer import extract_negations, extract_numbers, tokenize

_CITATION_TAG_RE = re.compile(r"\[[A-Za-z0-9_-]+\]")


def validate_answer_record(
    answer_record: Dict[str, Any],
    retrieval_record: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate citation integrity, lexical/numeric grounding, and negation preservation."""
    query_id = answer_record["query_id"]
    issues: List[str] = []

    answer_text = str(answer_record.get("answer", "")).strip()
    citations = list(answer_record.get("citations", []))
    used_fallback = bool(answer_record.get("used_fallback", False))
    retrieved_doc_ids = list(answer_record.get("retrieved_doc_ids", []))

    retrieved_by_doc: Dict[str, Dict[str, Any]] = {
        item["doc_id"]: item for item in retrieval_record.get("results", [])
    }

    if used_fallback:
        if answer_text != FALLBACK_ANSWER:
            issues.append("Fallback record must use INSUFFICIENT_EVIDENCE as answer.")
        if citations:
            issues.append("Fallback record must not include citations.")
        return {
            "query_id": query_id,
            "passed": len(issues) == 0,
            "issues": issues,
        }

    # Non-fallback checks
    if not answer_text or answer_text == FALLBACK_ANSWER:
        issues.append("Non-fallback record has empty or fallback answer text.")

    if not citations:
        issues.append("Non-fallback answer must include at least one citation.")

    valid_cited_ids: List[str] = []
    for doc_id in citations:
        if doc_id not in retrieved_doc_ids or doc_id not in retrieved_by_doc:
            issues.append(f"Cited doc_id '{doc_id}' was not retrieved for this query.")
        else:
            valid_cited_ids.append(doc_id)

    if valid_cited_ids and answer_text and answer_text != FALLBACK_ANSWER:
        cited_context = " ".join(
            str(retrieved_by_doc[doc_id].get("chunk_text", ""))
            for doc_id in valid_cited_ids
        )
        cleaned_answer = _CITATION_TAG_RE.sub(" ", answer_text).strip()

        # Numeric containment check
        answer_nums = extract_numbers(cleaned_answer)
        cited_nums = extract_numbers(cited_context)
        extra_nums = sorted(answer_nums - cited_nums)
        if extra_nums:
            issues.append(f"Unsupported numeric claim(s) in answer: {extra_nums}.")

        # Lexical content token containment check
        answer_tokens = set(tokenize(cleaned_answer))
        cited_tokens = set(tokenize(cited_context))
        extra_tokens = sorted(answer_tokens - cited_tokens)
        if extra_tokens:
            issues.append(
                f"Unsupported content token(s) not grounded in cited context: {extra_tokens}."
            )

        # Negation integrity check
        answer_negs = extract_negations(cleaned_answer)
        cited_negs = extract_negations(cited_context)
        added_negs = sorted(answer_negs - cited_negs)
        if added_negs:
            issues.append(
                f"Answer introduces negation(s) absent from cited context: {added_negs}."
            )
        if cited_negs and not answer_negs:
            issues.append("Answer omits negation/prohibition present in cited context.")

    return {
        "query_id": query_id,
        "passed": len(issues) == 0,
        "issues": issues,
    }


def enforce_validation_gate(
    answer_records: List[Dict[str, Any]],
    retrieval_results: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run validation gate on all draft answers and convert failed answers to fallback."""
    retrieval_by_qid = {entry["query_id"]: entry for entry in retrieval_results}

    final_answers: List[Dict[str, Any]] = []
    validation_report: List[Dict[str, Any]] = []

    for record in answer_records:
        qid = record["query_id"]
        retrieval_entry = retrieval_by_qid.get(qid, {"query_id": qid, "results": []})
        report = validate_answer_record(record, retrieval_entry)
        validation_report.append(report)

        if report["passed"]:
            final_answers.append(dict(record))
        else:
            final_answers.append(
                {
                    "query_id": qid,
                    "question": record["question"],
                    "retrieved_doc_ids": list(record.get("retrieved_doc_ids", [])),
                    "answer": FALLBACK_ANSWER,
                    "citations": [],
                    "used_fallback": True,
                }
            )

    return final_answers, validation_report
