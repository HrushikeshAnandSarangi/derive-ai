"""Replayable CLI entry point for the offline RAG pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from rag_pipeline.generator import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_COVERAGE,
    DEFAULT_MIN_MATCHED_TERMS,
    generate_answers,
)
from rag_pipeline.ingest import load_or_build_index, validate_queries
from rag_pipeline.io_utils import build_final_responses, load_json, save_json
from rag_pipeline.retriever import build_retriever, run_retrieval
from rag_pipeline.validator import enforce_validation_gate


def run_pipeline(
    kb_path: str | Path = "kb_documents.json",
    queries_path: str | Path = "queries.json",
    out_dir: str | Path = ".",
    cache_dir: str | Path = ".cache",
    use_cache: bool = True,
    top_k: int = 3,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    min_matched_terms: int = DEFAULT_MIN_MATCHED_TERMS,
) -> Dict[str, Any]:
    """Execute Ingestion -> Retrieval -> Generation -> Validation and write outputs."""
    output_root = Path(out_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    # Stage 1: Ingest & cache KB index
    index_data = load_or_build_index(
        kb_path=kb_path,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )

    # Stage 2: Retrieve top-k results per query
    queries = validate_queries(load_json(queries_path))
    retriever_state = build_retriever(index_data)
    retrieval_results = run_retrieval(
        queries=queries,
        retriever_state=retriever_state,
        top_k=top_k,
    )
    save_json(output_root / "retrieval_results.json", retrieval_results)

    # Stage 3: Generate grounded draft answers
    draft_answers = generate_answers(
        retrieval_results=retrieval_results,
        min_confidence=min_confidence,
        min_coverage=min_coverage,
        min_matched_terms=min_matched_terms,
    )

    # Stage 4: Validate & enforce fallback on ungrounded outputs
    final_answers, validation_report = enforce_validation_gate(
        answer_records=draft_answers,
        retrieval_results=retrieval_results,
    )
    save_json(output_root / "answers.json", final_answers)
    save_json(output_root / "validation_report.json", validation_report)

    # Stage 5 (Stretch): Cleaned product output
    final_responses = build_final_responses(final_answers)
    save_json(output_root / "final_responses.json", final_responses)

    return {
        "cache_hit": bool(index_data.get("cache_hit", False)),
        "kb_hash": index_data["kb_hash"],
        "num_docs": len(index_data["doc_order"]),
        "num_chunks": len(index_data["chunk_order"]),
        "num_queries": len(queries),
        "fallbacks": sum(1 for item in final_answers if item["used_fallback"]),
        "validation_failures": sum(1 for item in validation_report if not item["passed"]),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for replayable pipeline runs."""
    parser = argparse.ArgumentParser(description="Run the offline BM25 RAG pipeline.")
    parser.add_argument("--kb", default="kb_documents.json", help="Path to kb_documents.json")
    parser.add_argument("--queries", default="queries.json", help="Path to queries.json")
    parser.add_argument("--out-dir", default=".", help="Directory for output artifacts")
    parser.add_argument("--cache-dir", default=".cache", help="Directory for Stage 1 KV cache")
    parser.add_argument("--no-cache", action="store_true", help="Disable Stage 1 KV cache")
    parser.add_argument("--top-k", type=int, default=3, help="Top results to retrieve per query")
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=DEFAULT_MIN_CONFIDENCE,
        help="Minimum normalized confidence threshold [0.0, 1.0]",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=DEFAULT_MIN_COVERAGE,
        help="Minimum query-term coverage ratio [0.0, 1.0]",
    )
    parser.add_argument(
        "--min-matched-terms",
        type=int,
        default=DEFAULT_MIN_MATCHED_TERMS,
        help="Minimum distinct query terms required to match top chunk",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    summary = run_pipeline(
        kb_path=args.kb,
        queries_path=args.queries,
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        use_cache=not args.no_cache,
        top_k=args.top_k,
        min_confidence=args.min_confidence,
        min_coverage=args.min_coverage,
        min_matched_terms=args.min_matched_terms,
    )
    print(
        f"Pipeline complete: {summary['num_queries']} queries processed across "
        f"{summary['num_docs']} docs ({summary['num_chunks']} chunks) | "
        f"cache_hit={summary['cache_hit']} | fallbacks={summary['fallbacks']} | "
        f"validation_failures={summary['validation_failures']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
