"""Unit and integration tests for every module, boundary, and mutation in the RAG pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from main import main as cli_main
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
from validate import main as validate_cli_main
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
    assert light_stem("categories") == "category"
    assert light_stem("batches") == "batch"
    assert light_stem("addresses") == "address"
    assert light_stem("pending") == "pend"
    assert light_stem("updating") == "updat"
    assert light_stem("verified") == "verify"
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
    assert extract_negations("Users can't and shouldn't skip verification; it won't pass.") == {
        "can't",
        "shouldn't",
        "won't",
    }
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
        validate_kb_documents({"not": "a list"})
    with pytest.raises(ValueError):
        validate_kb_documents([{"doc_id": "", "title": "A", "text": "B"}])
    with pytest.raises(ValueError):
        validate_kb_documents([{"doc_id": "D1", "title": "  ", "text": "  "}])
    with pytest.raises(ValueError):
        validate_kb_documents([
            {"doc_id": "D1", "title": "A", "text": "B"},
            {"doc_id": "D1", "title": "C", "text": "D"},
        ])

    queries = [{"query_id": "Q1", "question": "How?"}]
    assert validate_queries(queries)[0]["query_id"] == "Q1"
    with pytest.raises(ValueError):
        validate_queries({"not": "a list"})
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


def test_chunk_document_boundaries_and_overlap() -> None:
    short_doc = {"doc_id": "D1", "title": "Short", "text": "One short line. Two short lines."}
    short_chunks = chunk_document(short_doc, max_words=50, overlap_sentences=1)
    assert len(short_chunks) == 1
    assert short_chunks[0]["chunk_id"] == "D1#0"

    # Title-only / empty text document
    empty_body_chunks = chunk_document({"doc_id": "D_EMPTY", "title": "Only title", "text": ""})
    assert len(empty_body_chunks) == 1
    assert empty_body_chunks[0]["text"] == ""
    assert empty_body_chunks[0]["body_tokens"] == []

    # Invalid chunk params
    with pytest.raises(ValueError):
        chunk_document(short_doc, max_words=0)
    with pytest.raises(ValueError):
        chunk_document(short_doc, max_words=20, overlap_sentences=-1)

    # Exact sentence overlap check
    sents = [f"Sentence {i} holds policy detail {i}." for i in range(1, 7)]
    overlap_doc = {"doc_id": "D2", "title": "Overlap", "text": " ".join(sents)}
    chunks = chunk_document(overlap_doc, max_words=14, overlap_sentences=1)
    assert len(chunks) >= 3
    first_chunk_last_sentence = split_sentences(chunks[0]["text"])[-1]
    assert chunks[1]["text"].startswith(first_chunk_last_sentence)


def test_compute_kb_hash_and_cache_invalidation(tmp_path: Path) -> None:
    kb_file = tmp_path / "kb_documents.json"
    cache_dir = tmp_path / ".cache"

    kb_data = [{"doc_id": "D1", "title": "Alpha", "text": "Reset password within 30 minutes."}]
    kb_file.write_text(json.dumps(kb_data), encoding="utf-8")

    hash1 = compute_kb_hash(kb_file, max_words=100, overlap_sentences=1)
    hash_diff_cfg = compute_kb_hash(kb_file, max_words=50, overlap_sentences=1)
    assert hash_diff_cfg != hash1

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


def test_build_retriever_single_and_tiny_corpus_guards(tmp_path: Path) -> None:
    # N = 1 single-document corpus
    kb_single = tmp_path / "kb_single.json"
    kb_single.write_text(
        json.dumps([{"doc_id": "S1", "title": "Login", "text": "Reset password via email link."}]),
        encoding="utf-8",
    )
    single_state = build_retriever(load_or_build_index(kb_single, use_cache=False))
    single_res = retrieve_top_k("How to reset password?", single_state, top_k=3)
    assert len(single_res) == 1
    assert single_res[0]["doc_id"] == "S1"
    assert single_res[0]["bm25_score"] > 0.0
    assert single_res[0]["confidence"] > 0.0

    # N = 2 tiny corpus
    kb_tiny = tmp_path / "kb_tiny.json"
    kb_tiny.write_text(
        json.dumps([
            {"doc_id": "X1", "title": "Account login", "text": "Account login uses two-factor codes."},
            {"doc_id": "X2", "title": "Account payout", "text": "Account payout takes 2 business days."},
        ]),
        encoding="utf-8",
    )
    tiny_state = build_retriever(load_or_build_index(kb_tiny, use_cache=False))
    tiny_res = retrieve_top_k("How long does account payout take?", tiny_state, top_k=3)
    assert len(tiny_res) == 2
    assert tiny_res[0]["doc_id"] == "X2"
    assert tiny_res[0]["bm25_score"] > 0.0
    assert tiny_res[0]["confidence"] > 0.0


def test_title_weight_disambiguates_identical_bodies(tmp_path: Path) -> None:
    kb_file = tmp_path / "kb_title_tie.json"
    shared_body = "Standard compliance procedures apply to all customer requests."
    kb_file.write_text(
        json.dumps([
            {"doc_id": "D_A", "title": "Account closure", "text": shared_body},
            {"doc_id": "D_B", "title": "Margin call", "text": shared_body},
            {"doc_id": "D_C", "title": "Deposit limits", "text": shared_body},
        ]),
        encoding="utf-8",
    )
    state = build_retriever(load_or_build_index(kb_file, use_cache=False))
    res = retrieve_top_k("Margin call", state, top_k=3)
    assert res[0]["doc_id"] == "D_B"
    assert res[0]["title_score"] > 0.0
    assert res[0]["bm25_score"] > res[1]["bm25_score"]

    # Mutating title_weight to 0.0 collapses the distinction
    res_no_title = retrieve_top_k("Margin call", state, top_k=3, title_weight=0.0)
    assert res_no_title[0]["bm25_score"] == 0.0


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
    assert compute_confidence(0.0, q_toks, set(), state) == 0.0
    low_conf = compute_confidence(0.5, q_toks, {"limit"}, state)
    high_conf = compute_confidence(5.0, q_toks, set(q_toks), state)
    assert 0.0 < low_conf < high_conf <= 1.0


def test_retrieve_top_k_dedup_and_empty_query(tmp_path: Path) -> None:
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
    assert len({r["doc_id"] for r in results}) == 3
    assert results[0]["doc_id"] == "D2"
    assert [r["rank"] for r in results] == [1, 2, 3]

    # Zero-match and stopwords-only queries return 3 entries at 0.0 confidence
    for q in ("Quantum telescope nebula", "What is the?", ""):
        zero_results = retrieve_top_k(q, state, top_k=3)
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


def test_select_answer_threshold_boundaries_and_empty_chunk() -> None:
    def make_entry(
        conf: float,
        cov: float,
        text: str = "Grounded policy text.",
        matched_terms: list[str] | None = None,
    ) -> dict:
        return {
            "query_id": "Q1",
            "question": "Question?",
            "results": [
                {
                    "doc_id": "D1",
                    "title": "Policy",
                    "chunk_text": text,
                    "confidence": conf,
                    "query_coverage": cov,
                    "matched_terms": ["grounded", "policy"] if matched_terms is None else matched_terms,
                    "rank": 1,
                }
            ],
        }

    # Exact pass boundary (0.35, 0.30, 2 matched terms)
    at_boundary = select_answer_from_retrieval(make_entry(0.35, 0.30))
    assert at_boundary["used_fallback"] is False
    assert at_boundary["citations"] == ["D1"]

    # Just below confidence boundary
    below_conf = select_answer_from_retrieval(make_entry(0.3499, 0.90))
    assert below_conf["used_fallback"] is True
    assert below_conf["answer"] == FALLBACK_ANSWER
    assert below_conf["citations"] == []

    # Just below coverage boundary
    below_cov = select_answer_from_retrieval(make_entry(0.90, 0.2999))
    assert below_cov["used_fallback"] is True
    assert below_cov["answer"] == FALLBACK_ANSWER

    # Single matched term rejected to block title-noun false positives
    single_term = select_answer_from_retrieval(make_entry(0.80, 0.50, matched_terms=["card"]))
    assert single_term["used_fallback"] is True
    assert single_term["answer"] == FALLBACK_ANSWER

    # High confidence on title-only empty chunk must still fallback
    empty_chunk = select_answer_from_retrieval(make_entry(0.90, 1.0, text="   "))
    assert empty_chunk["used_fallback"] is True
    assert empty_chunk["answer"] == FALLBACK_ANSWER


def test_generate_answers_schema() -> None:
    out = generate_answers([{"query_id": "Q1", "question": "Empty?", "results": []}])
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
            },
            {
                "doc_id": "D3",
                "chunk_text": "Archived accounts can usually be restored.",
            },
        ],
    }

    valid = {
        "query_id": "Q1",
        "question": "Can support bypass?",
        "retrieved_doc_ids": ["D2", "D3"],
        "answer": "Support agents cannot bypass a manual review after 24 hours.",
        "citations": ["D2"],
        "used_fallback": False,
    }
    assert validate_answer_record(valid, retrieval)["passed"] is True

    # Inline [D2] citation tag stripping should still pass lexical grounding
    inline_tagged = {**valid, "answer": "Support agents cannot bypass a manual review after 24 hours. [D2]"}
    assert validate_answer_record(inline_tagged, retrieval)["passed"] is True

    # Empty non-fallback answer
    assert validate_answer_record({**valid, "answer": ""}, retrieval)["passed"] is False

    # Missing citation
    assert validate_answer_record({**valid, "citations": []}, retrieval)["passed"] is False

    # Citation not retrieved
    assert validate_answer_record({**valid, "citations": ["D9"]}, retrieval)["passed"] is False

    # Unsupported number
    rep_num = validate_answer_record(
        {**valid, "answer": "Support agents cannot bypass a manual review after 48 hours."},
        retrieval,
    )
    assert rep_num["passed"] is False
    assert any("numeric" in issue.lower() for issue in rep_num["issues"])

    # Unsupported claim token
    assert (
        validate_answer_record(
            {**valid, "answer": "Support agents cannot bypass a manual review immediately."},
            retrieval,
        )["passed"]
        is False
    )

    # Dropped negation
    rep_neg = validate_answer_record(
        {**valid, "answer": "Support agents bypass a manual review after 24 hours."},
        retrieval,
    )
    assert rep_neg["passed"] is False
    assert any("negation" in issue.lower() for issue in rep_neg["issues"])

    # Added negation absent from cited context
    rep_add_neg = validate_answer_record(
        {
            **valid,
            "answer": "Archived accounts cannot be restored.",
            "citations": ["D3"],
        },
        retrieval,
    )
    assert rep_add_neg["passed"] is False
    assert any("introduces negation" in issue.lower() for issue in rep_add_neg["issues"])

    # Malformed fallback records
    assert (
        validate_answer_record(
            {**valid, "used_fallback": True, "answer": FALLBACK_ANSWER, "citations": ["D2"]},
            retrieval,
        )["passed"]
        is False
    )
    assert (
        validate_answer_record(
            {**valid, "used_fallback": True, "answer": "Not fallback text", "citations": []},
            retrieval,
        )["passed"]
        is False
    )
    assert (
        validate_answer_record(
            {**valid, "used_fallback": True, "answer": FALLBACK_ANSWER, "citations": []},
            retrieval,
        )["passed"]
        is True
    )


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
# Stage 5 / Integration, CLI & Artifact Verification tests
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
    assert build_final_responses(final_answers) == [
        {
            "query_id": "Q1",
            "question": "Q?",
            "answer": "Grounded text.",
            "citations": ["D1"],
            "used_fallback": False,
        }
    ]


def test_cli_entrypoints_and_validate_error_branches(tmp_path: Path) -> None:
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

    exit_code = cli_main([
        "--kb", str(kb_path),
        "--queries", str(queries_path),
        "--out-dir", str(tmp_path),
        "--cache-dir", str(tmp_path / ".cache"),
        "--no-cache",
        "--min-confidence", "0.35",
        "--min-coverage", "0.30",
        "--min-matched-terms", "2",
    ])
    assert exit_code == 0

    (tmp_path / "run_summary.md").write_text("# Summary\nTest run.\n", encoding="utf-8")
    assert validate_cli_main(["--dir", str(tmp_path)]) == 0

    answers = json.loads((tmp_path / "answers.json").read_text(encoding="utf-8"))
    by_qid = {a["query_id"]: a for a in answers}
    assert by_qid["U1"]["citations"] == ["KB_A"]
    assert by_qid["U1"]["used_fallback"] is False
    assert by_qid["U2"]["citations"] == ["KB_B"]
    assert by_qid["U2"]["used_fallback"] is False
    assert by_qid["U3"]["answer"] == FALLBACK_ANSWER
    assert by_qid["U3"]["used_fallback"] is True

    # Mutation 1: fallback record with non-empty citations
    bad_fb = json.loads((tmp_path / "answers.json").read_text(encoding="utf-8"))
    bad_fb[2]["citations"] = ["KB_A"]
    (tmp_path / "answers.json").write_text(json.dumps(bad_fb), encoding="utf-8")
    assert verify_artifacts(tmp_path)

    # Mutation 2: validation_report failed but answers.json not converted
    (tmp_path / "answers.json").write_text(json.dumps(answers), encoding="utf-8")
    rep = json.loads((tmp_path / "validation_report.json").read_text(encoding="utf-8"))
    rep[0]["passed"] = False
    rep[0]["issues"] = ["Injected failure"]
    (tmp_path / "validation_report.json").write_text(json.dumps(rep), encoding="utf-8")
    assert verify_artifacts(tmp_path)

    # Mutation 3: wrong retrieval_results count
    rep[0]["passed"] = True
    rep[0]["issues"] = []
    (tmp_path / "validation_report.json").write_text(json.dumps(rep), encoding="utf-8")
    ret = json.loads((tmp_path / "retrieval_results.json").read_text(encoding="utf-8"))
    ret[0]["results"] = ret[0]["results"][:1]
    (tmp_path / "retrieval_results.json").write_text(json.dumps(ret), encoding="utf-8")
    assert verify_artifacts(tmp_path)

    # Mutation 4: invalid JSON
    (tmp_path / "final_responses.json").write_text("{broken json", encoding="utf-8")
    assert validate_cli_main(["--dir", str(tmp_path)]) == 1

    # Mutation 5: missing artifact
    (tmp_path / "run_summary.md").unlink()
    assert verify_artifacts(tmp_path)


def test_synthetic_inputs_fixture_regression(tmp_path: Path) -> None:
    syn_dir = Path("synthetic_inputs")
    kb_path = syn_dir / "kb_documents.json"
    queries_path = syn_dir / "queries.json"
    expected = json.loads((syn_dir / "expected_labels.json").read_text(encoding="utf-8"))

    summary = run_pipeline(
        kb_path=kb_path,
        queries_path=queries_path,
        out_dir=tmp_path,
        cache_dir=tmp_path / ".cache",
        use_cache=False,
    )
    assert summary["num_queries"] == 12
    assert summary["validation_failures"] == 0

    (tmp_path / "kb_documents.json").write_text(kb_path.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "queries.json").write_text(queries_path.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "run_summary.md").write_text("# Synthetic\n", encoding="utf-8")
    assert verify_artifacts(tmp_path) == []

    answers = json.loads((tmp_path / "answers.json").read_text(encoding="utf-8"))
    by_qid = {a["query_id"]: a for a in answers}

    # Answerable queries SQ1-SQ5 must cite gold doc
    for qid in ("SQ1", "SQ2", "SQ3", "SQ4", "SQ5"):
        assert by_qid[qid]["used_fallback"] is False
        assert by_qid[qid]["citations"] == [expected[qid]]

    # All out-of-KB traps SQ6-SQ12 (including short single-term title traps) must trigger fallback
    for qid in ("SQ6", "SQ7", "SQ8", "SQ9", "SQ10", "SQ11", "SQ12"):
        assert by_qid[qid]["used_fallback"] is True
        assert by_qid[qid]["answer"] == FALLBACK_ANSWER
