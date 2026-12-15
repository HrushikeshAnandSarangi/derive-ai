"""Standalone verification script for pipeline artifacts and grounding invariants."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, List

from rag_pipeline.generator import FALLBACK_ANSWER

REQUIRED_JSON_ARTIFACTS = (
    "kb_documents.json",
    "queries.json",
    "retrieval_results.json",
    "answers.json",
    "validation_report.json",
    "final_responses.json",
)
REQUIRED_ALL_ARTIFACTS = REQUIRED_JSON_ARTIFACTS + ("run_summary.md",)


def _load_json_checked(path: Path, errors: List[str]) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Invalid JSON in {path.name}: {exc}")
        return None


def verify_artifacts(root_dir: str | Path = ".") -> List[str]:
    """Verify all required artifacts, schemas, retrieval coverage, and citation invariants."""
    root = Path(root_dir)
    errors: List[str] = []

    for filename in REQUIRED_ALL_ARTIFACTS:
        if not (root / filename).exists():
            errors.append(f"Missing required artifact: {filename}")

    if errors:
        return errors

    loaded = {
        name: _load_json_checked(root / name, errors)
        for name in REQUIRED_JSON_ARTIFACTS
    }
    if errors:
        return errors

    kb_docs = loaded["kb_documents.json"]
    queries = loaded["queries.json"]
    retrieval_results = loaded["retrieval_results.json"]
    answers = loaded["answers.json"]
    validation_report = loaded["validation_report.json"]
    final_responses = loaded["final_responses.json"]

    if not isinstance(kb_docs, list) or len(kb_docs) == 0:
        errors.append("kb_documents.json must be a non-empty list.")
        return errors
    if not isinstance(queries, list):
        errors.append("queries.json must be a list.")
        return errors

    expected_qids = [q["query_id"] for q in queries]
    expected_top_k = min(3, len(kb_docs))

    # Check retrieval_results.json
    if not isinstance(retrieval_results, list):
        errors.append("retrieval_results.json must be a list.")
        return errors

    ret_by_qid = {item.get("query_id"): item for item in retrieval_results if isinstance(item, dict)}
    for qid in expected_qids:
        entry = ret_by_qid.get(qid)
        if entry is None:
            errors.append(f"Missing retrieval results for query '{qid}'.")
            continue
        results = entry.get("results")
        if not isinstance(results, list) or len(results) != expected_top_k:
            errors.append(
                f"Query '{qid}' expected {expected_top_k} retrieval results, found {len(results) if isinstance(results, list) else 'invalid'}."
            )
            continue
        for r in results:
            for field in ("doc_id", "title", "chunk_text", "rank"):
                if field not in r:
                    errors.append(f"Query '{qid}' retrieval item missing field '{field}'.")
            if "bm25_score" not in r and "confidence" not in r:
                errors.append(f"Query '{qid}' retrieval item missing relevance score.")

    # Check answers.json
    if not isinstance(answers, list):
        errors.append("answers.json must be a list.")
        return errors

    ans_by_qid = {item.get("query_id"): item for item in answers if isinstance(item, dict)}
    for qid in expected_qids:
        ans = ans_by_qid.get(qid)
        if ans is None:
            errors.append(f"Missing answer record for query '{qid}'.")
            continue
        for field in ("query_id", "question", "retrieved_doc_ids", "answer", "citations", "used_fallback"):
            if field not in ans:
                errors.append(f"Answer for '{qid}' missing field '{field}'.")

        retrieved_ids = set(ans.get("retrieved_doc_ids", []))
        citations = ans.get("citations", [])
        used_fallback = ans.get("used_fallback")

        if used_fallback:
            if ans.get("answer") != FALLBACK_ANSWER or citations:
                errors.append(
                    f"Fallback answer for '{qid}' must be '{FALLBACK_ANSWER}' with empty citations."
                )
        else:
            if not citations:
                errors.append(f"Non-fallback answer for '{qid}' has no citations.")
            for cid in citations:
                if cid not in retrieved_ids:
                    errors.append(
                        f"Answer for '{qid}' cites '{cid}' which is not in retrieved_doc_ids {sorted(retrieved_ids)}."
                    )

    # Check validation_report.json
    if not isinstance(validation_report, list):
        errors.append("validation_report.json must be a list.")
        return errors

    rep_by_qid = {item.get("query_id"): item for item in validation_report if isinstance(item, dict)}
    for qid in expected_qids:
        rep = rep_by_qid.get(qid)
        if rep is None:
            errors.append(f"Missing validation report entry for '{qid}'.")
            continue
        if not isinstance(rep.get("passed"), bool) or not isinstance(rep.get("issues"), list):
            errors.append(f"Invalid validation report schema for '{qid}'.")
            continue
        if rep["passed"] is False:
            ans = ans_by_qid.get(qid, {})
            if not ans.get("used_fallback") or ans.get("answer") != FALLBACK_ANSWER:
                errors.append(
                    f"Query '{qid}' failed validation but was not converted to fallback."
                )

    # Check final_responses.json
    if not isinstance(final_responses, list) or len(final_responses) != len(expected_qids):
        errors.append("final_responses.json must contain one cleaned record per query.")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate generated RAG pipeline artifacts.")
    parser.add_argument("--dir", default=".", help="Directory containing pipeline artifacts")
    args = parser.parse_args(argv)

    errors = verify_artifacts(args.dir)
    if errors:
        print("VALIDATION FAILED:", file=sys.stderr)
        for err in errors:
            print(f" - {err}", file=sys.stderr)
        return 1

    print("ALL VALIDATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
