"""Unit and integration tests for every module and function in the RAG pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from main import run_pipeline
from rag_pipeline.generator import FALLBACK_ANSWER, generate_answers, select_answer_from_retrieval
from rag_pipeline.ingest import (
    chunk_document,
    compute_kb_hash,
    load_or_build_index,
    split_sentences,
    validate_kb_documents,
    validate_queries,
)
from rag_pipeline.io_utils import build_final_responses
from rag_pipeline.retriever import (
    build_retriever,
    compute_confidence,
    retrieve_top_k,
    run_retrieval,
)
from rag_pipeline.tokenizer import (
    extract_negations,
    extract_numbers,
    light_stem,
    tokenize,
)
from rag_pipeline.validator import enforce_validation_gate, validate_answer_record
from validate import verify_artifacts


# ---------------------------------------------------------------------------
# Stage 0 / Tokenizer unit tests
# ---------------------------------------------------------------------------


def test_light_stem() -> None:
    assert light_stem("withdrawals") == "withdrawal"
    assert light_stem("manually") == "manual"
    assert light_stem("acceptable") == "accept"
    assert light_stem("accepted") == "accept"
    assert light_stem("archived") == "archiv"
    assert light_stem("archive") == "archiv"
    assert light_stem("access") == "access"
    assert light_stem("address") == "address"
    assert light_stem("reply") == "reply"
    assert light_stem("30") == "30"


def test_tokenize() -> None:
    tokens = tokenize("I uploaded a screenshot of my bank app! Is that acceptable after 30 minutes?")
    assert "screenshot" in tokens
    assert "bank" in tokens
    assert "accept" in tokens
    assert "30" in tokens
    assert "minut" in tokens
    assert "is" not in tokens
    assert "my" not in tokens
    assert tokenize("   ") == []


def test_extract_numbers() -> None:
    assert extract_numbers("Wait 30 minutes or 6 months and 12.5% fee.") == {"30", "6", "12.5%"}
    assert extract_numbers("No numbers present here.") == set()


def test_extract_negations() -> None:
    assert extract_negations("Support agents cannot bypass a manual review.") == {"cannot"}
    assert extract_negations("Screenshots are not accepted.") == {"not"}
    assert extract_negations("You will receive notice soon.") == set()


# ---------------------------------------------------------------------------
# Stage 1 / Ingest & Cache unit tests
# ---------------------------------------------------------------------------


def test_validate_kb_documents_and_queries() -> None:
    docs = [{"doc_id": "D1", "title": "Title", "text": "Body."}]
    assert validate_kb_documents(docs)[0]["doc_id"] == "D1"

    with pytest.raises(ValueError):
        validate_kb_documents([])
    with pytest.raises(ValueError):
        validate_kb_documents([
            {"doc_id": "D1", "title": "A", "text": "B"},
            {"doc_id": "D1", "title": "C", "text": "D"},
        ])

    queries = [{"query_id": "Q1", "question": "How?"}]
    assert validate_queries(queries)[0]["query_id"] == "Q1"
    with pytest.raises(ValueError):
        validate_queries([
            {"query_id": "Q1", "question": "A"},
            {"query_id": "Q1", "question": "B"},
        ])


def test_split_sentences() -> None:
    text = "First sentence costs 1.5 USD. Second sentence! Third?"
    assert split_sentences(text) == [
        "First sentence costs 1.5 USD.",
        "Second sentence!",
        "Third?",
    ]
    assert split_sentences("   ") == []


def test_chunk_document() -> None:
    short_doc = {"doc_id": "D1", "title": "Short", "text": "One short line. Two short lines."}
    short_chunks = chunk_document(short_doc, max_words=50, overlap_sentences=1)
    assert len(short_chunks) == 1
    assert short_chunks[0]["chunk_id"] == "D1#0"

    long_text = " ".join(f"Sentence number {i} contains unique detail {i}." for i in range(1, 12))
    long_doc = {"doc_id": "D2", "title": "Long", "text": long_text}
    long_chunks = chunk_document(long_doc, max_words=20, overlap_sentences=1)
    assert len(long_chunks) > 2
    assert all(c["doc_id"] == "D2" and c["title"] == "Long" for c in long_chunks)


def test_compute_kb_hash_and_cache_invalidation(tmp_path: Path) -> None:
    kb_file = tmp_path / "kb_documents.json"
    cache_dir = tmp_path / ".cache"

    kb_data = [{"doc_id": "D1", "title": "Alpha", "text": "Reset password within 30 minutes."}]
    kb_file.write_text(json.dumps(kb_data), encoding="utf-8")

    hash1 = compute_kb_hash(kb_file)
    idx1 = load_or_build_index(kb_file, cache_dir=cache_dir, use_cache=True)
    assert idx1["cache_hit"] is False
    assert "D1" in idx1["doc_map"]

    idx2 = load_or_build_index(kb_file, cache_dir=cache_dir, use_cache=True)
    assert idx2["cache_hit"] is True
    assert idx2["kb_hash"] == hash1

    # Swap KB content -> hash changes -> cache misses cleanly
    kb_data[0]["text"] = "Updated policy text with 60 minutes."
    kb_file.write_text(json.dumps(kb_data), encoding="utf-8")
    hash2 = compute_kb_hash(kb_file)
    assert hash2 != hash1

    idx3 = load_or_build_index(kb_file, cache_dir=cache_dir, use_cache=True)
    assert idx3["cache_hit"] is False
    assert idx3["kb_hash"] == hash2

    idx4 = load_or_build_index(kb_file, cache_dir=cache_dir, use_cache=False)
    assert idx4["cache_hit"] is False


# ---------------------------------------------------------------------------
# Stage 2 / Retriever unit tests
# ---------------------------------------------------------------------------


def test_build_retriever_and_tiny_corpus_guard(tmp_path: Path) -> None:
    kb_file = tmp_path / "kb_tiny.json"
    kb_file.write_text(
        json.dumps([
            {"doc_id": "X1", "title": "Account login", "text": "Account login uses two-factor codes."},
            {"doc_id": "X2", "title": "Account payout", "text": "Account payout takes 2 business days."},
        ]),
        encoding="utf-8",
    )
    index_data = load_or_build_index(kb_file, use_cache=False)
    state = build_retriever(index_data)
    results = retrieve_top_k("How long does account payout take?", state, top_k=3)
    assert len(results) == 2
    assert results[0]["doc_id"] == "X2"
    assert results[0]["bm25_score"] > 0.0
    assert results[0]["confidence"] > 0.0


def test_compute_confidence_bounds(tmp_path: Path) -> None:
    kb_file = tmp_path / "kb.json"
    kb_file.write_text(
        json.dumps([
            {"doc_id": "D1", "title": "Billing", "text": "Invoices are sent monthly."},
            {"doc_id": "D2", "title": "Security", "text": "Two-factor codes expire in 5 minutes."},
            {"doc_id": "D3", "title": "Limits", "text": "Daily transfer limit is 5000 USD."},
        ]),
        encoding="utf-8",
    )
    state = build_retriever(load_or_build_index(kb_file, use_cache=False))
    q_toks = tokenize("What is the daily transfer limit?")
    zero_conf = compute_confidence(0.0, q_toks, set(), state)
    assert zero_conf == 0.0
    low_conf = compute_confidence(0.5, q_toks, {"limit"}, state)
    high_conf = compute_confidence(5.0, q_toks, set(q_toks), state)
    assert 0.0 < low_conf < high_conf <= 1.0


def test_retrieve_top_k_title_boost_and_dedup(tmp_path: Path) -> None:
    kb_file = tmp_path / "kb_multi.json"
    long_body = " ".join(
        f"General policy clause {i} applies to standard accounts." for i in range(1, 15)
    ) + " Specific rule for wire transfer refund timelines."
    kb_file.write_text(
        json.dumps([
            {"doc_id": "D1", "title": "General rules", "text": "Wire transfer fees apply."},
            {"doc_id": "D2", "title": "Wire transfer", "text": long_body},
            {"doc_id": "D3", "title": "Cards", "text": "Debit cards work in 10 currencies."},
            {"doc_id": "D4", "title": "Crypto", "text": "Wallet deposits confirm in 3 blocks."},
        ]),
        encoding="utf-8",
    )
    state = build_retriever(load_or_build_index(kb_file, max_words=25, overlap_sentences=0, use_cache=False))
    results = retrieve_top_k("Wire transfer refund", state, top_k=3)
    assert len(results) == 3
    doc_ids = [r["doc_id"] for r in results]
    assert len(set(doc_ids)) == 3
    assert results[0]["doc_id"] == "D2"
    assert [r["rank"] for r in results] == [1, 2, 3]

    # Zero-match query still returns 3 entries with 0.0 confidence
    zero_results = retrieve_top_k("Quantum telescope nebula", state, top_k=3)
    assert len(zero_results) == 3
    assert all(r["confidence"] == 0.0 for r in zero_results)


def test_run_retrieval_schema(tmp_path: Path) -> None:
    kb_file = tmp_path / "kb.json"
    kb_file.write_text(
        json.dumps([
            {"doc_id": "D1", "title": "A", "text": "Alpha text."},
            {"doc_id": "D2", "title": "B", "text": "Beta text."},
            {"doc_id": "D3", "title": "C", "text": "Gamma text."},
        ]),
        encoding="utf-8",
    )
    state = build_retriever(load_or_build_index(kb_file, use_cache=False))
    out = run_retrieval([{"query_id": "Q99", "question": "Alpha?"}], state, top_k=3)
    assert len(out) == 1
    assert out[0]["query_id"] == "Q99"
    assert len(out[0]["results"]) == 3
    for r in out[0]["results"]:
        assert {"doc_id", "title", "chunk_text", "bm25_score", "confidence", "rank"} <= set(r.keys())


# ---------------------------------------------------------------------------
# Stage 3 / Generator unit tests
# ---------------------------------------------------------------------------


def test_select_answer_from_retrieval_grounded_and_fallback() -> None:
    strong_entry = {
        "query_id": "Q1",
        "question": "Is screenshot accepted?",
        "results": [
            {
                "doc_id": "D4",
                "title": "Address verification",
                "chunk_text": "Screenshots are not accepted.",
                "confidence": 0.72,
                "query_coverage": 0.8,
                "rank": 1,
            },
            {
                "doc_id": "D1",
                "title": "Other",
                "chunk_text": "Other text.",
                "confidence": 0.05,
                "query_coverage": 0.0,
                "rank": 2,
            },
        ],
    }
    ans = select_answer_from_retrieval(strong_entry)
    assert ans["used_fallback"] is False
    assert ans["citations"] == ["D4"]
    assert ans["answer"] == "Screenshots are not accepted."
    assert ans["retrieved_doc_ids"] == ["D4", "D1"]

    weak_entry = {
        "query_id": "Q2",
        "question": "Do you support Apple Pay?",
        "results": [
            {
                "doc_id": "D1",
                "title": "Password reset",
                "chunk_text": "Support must verify identity.",
                "confidence": 0.12,
                "query_coverage": 0.33,
                "rank": 1,
            }
        ],
    }
    fallback = select_answer_from_retrieval(weak_entry)
    assert fallback["used_fallback"] is True
    assert fallback["answer"] == FALLBACK_ANSWER
    assert fallback["citations"] == []


def test_generate_answers_schema() -> None:
    entries = [
        {
            "query_id": "Q1",
            "question": "Empty?",
            "results": [],
        }
    ]
    out = generate_answers(entries)
    assert len(out) == 1
    assert set(out[0].keys()) == {
        "query_id",
        "question",
        "retrieved_doc_ids",
        "answer",
        "citations",
        "used_fallback",
    }
    assert out[0]["used_fallback"] is True


# ---------------------------------------------------------------------------
# Stage 4 / Validator unit tests
# ---------------------------------------------------------------------------


def test_validate_answer_record_pass_and_failure_cases() -> None:
    retrieval = {
        "query_id": "Q1",
        "results": [
            {
                "doc_id": "D2",
                "chunk_text": "Support agents cannot bypass a manual review after 24 hours.",
            }
        ],
    }

    valid = {
        "query_id": "Q1",
        "question": "Can support bypass?",
        "retrieved_doc_ids": ["D2"],
        "answer": "Support agents cannot bypass a manual review after 24 hours.",
        "citations": ["D2"],
        "used_fallback": False,
    }
    assert validate_answer_record(valid, retrieval)["passed"] is True

    # Missing citation
    no_cite = {**valid, "citations": []}
    assert validate_answer_record(no_cite, retrieval)["passed"] is False

    # Citation not retrieved
    bad_cite = {**valid, "citations": ["D9"]}
    assert validate_answer_record(bad_cite, retrieval)["passed"] is False

    # Unsupported number
    bad_num = {**valid, "answer": "Support agents cannot bypass a manual review after 48 hours."}
    rep_num = validate_answer_record(bad_num, retrieval)
    assert rep_num["passed"] is False
    assert any("numeric" in issue.lower() for issue in rep_num["issues"])

    # Unsupported claim token
    bad_claim = {**valid, "answer": "Support agents cannot bypass a manual review immediately."}
    assert validate_answer_record(bad_claim, retrieval)["passed"] is False

    # Dropped negation
    dropped_neg = {**valid, "answer": "Support agents bypass a manual review after 24 hours."}
    rep_neg = validate_answer_record(dropped_neg, retrieval)
    assert rep_neg["passed"] is False
    assert any("negation" in issue.lower() for issue in rep_neg["issues"])


def test_enforce_validation_gate_converts_failures() -> None:
    retrieval_results = [
        {
            "query_id": "Q1",
            "results": [{"doc_id": "D1", "chunk_text": "Links expire after 30 minutes."}],
        }
    ]
    draft_answers = [
        {
            "query_id": "Q1",
            "question": "When do links expire?",
            "retrieved_doc_ids": ["D1"],
            "answer": "Links expire after 90 minutes.",
            "citations": ["D1"],
            "used_fallback": False,
        }
    ]
    final_answers, report = enforce_validation_gate(draft_answers, retrieval_results)
    assert report[0]["passed"] is False
    assert final_answers[0]["used_fallback"] is True
    assert final_answers[0]["answer"] == FALLBACK_ANSWER
    assert final_answers[0]["citations"] == []


# ---------------------------------------------------------------------------
# Stage 5 / Integration & Artifact Verification tests
# ---------------------------------------------------------------------------


def test_build_final_responses() -> None:
    final_answers = [
        {
            "query_id": "Q1",
            "question": "Q?",
            "retrieved_doc_ids": ["D1"],
            "answer": "Grounded text.",
            "citations": ["D1"],
            "used_fallback": False,
        }
    ]
    cleaned = build_final_responses(final_answers)
    assert cleaned == [
        {
            "query_id": "Q1",
            "question": "Q?",
            "answer": "Grounded text.",
            "citations": ["D1"],
            "used_fallback": False,
        }
    ]


def test_end_to_end_replacement_fixture_and_validate_script(tmp_path: Path) -> None:
    kb_path = tmp_path / "kb_documents.json"
    queries_path = tmp_path / "queries.json"

    kb_path.write_text(
        json.dumps([
            {
                "doc_id": "KB_A",
                "title": "Refund timeline",
                "text": "Approved card refunds settle within 5 business days.",
            },
            {
                "doc_id": "KB_B",
                "title": "API rate limits",
                "text": "Public endpoints allow up to 120 requests per minute.",
            },
            {
                "doc_id": "KB_C",
                "title": "Account closure",
                "text": "Accounts with zero balance can be closed from settings.",
            },
        ]),
        encoding="utf-8",
    )
    queries_path.write_text(
        json.dumps([
            {"query_id": "U1", "question": "How many days do card refunds take to settle?"},
            {"query_id": "U2", "question": "What is the API rate limit per minute?"},
            {"query_id": "U3", "question": "Do you support Apple Pay in Japan?"},
        ]),
        encoding="utf-8",
    )

    summary = run_pipeline(
        kb_path=kb_path,
        queries_path=queries_path,
        out_dir=tmp_path,
        cache_dir=tmp_path / ".cache",
        use_cache=True,
    )
    assert summary["num_queries"] == 3
    assert summary["validation_failures"] == 0

    (tmp_path / "run_summary.md").write_text("# Summary\nTest run.\n", encoding="utf-8")

    answers = json.loads((tmp_path / "answers.json").read_text(encoding="utf-8"))
    by_qid = {a["query_id"]: a for a in answers}
    assert by_qid["U1"]["citations"] == ["KB_A"]
    assert by_qid["U1"]["used_fallback"] is False
    assert by_qid["U2"]["citations"] == ["KB_B"]
    assert by_qid["U2"]["used_fallback"] is False
    assert by_qid["U3"]["answer"] == FALLBACK_ANSWER
    assert by_qid["U3"]["used_fallback"] is True

    # Validate artifacts pass
    assert verify_artifacts(tmp_path) == []

    # Corrupt answers.json (uncited non-fallback) -> verify_artifacts catches it
    answers[0]["citations"] = []
    (tmp_path / "answers.json").write_text(json.dumps(answers), encoding="utf-8")
    errors = verify_artifacts(tmp_path)
    assert errors
