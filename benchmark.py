"""End-to-end benchmark runner computing Retrieval, Grounding, Validation, and Replayability metrics."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

from main import run_pipeline
from rag_pipeline.generator import FALLBACK_ANSWER
from rag_pipeline.ingest import load_or_build_index
from rag_pipeline.io_utils import load_json
from rag_pipeline.retriever import build_retriever, run_retrieval
from rag_pipeline.tokenizer import extract_numbers, tokenize
from rag_pipeline.validator import enforce_validation_gate, validate_answer_record
from validate import verify_artifacts


SAMPLE_GOLD = {
    "Q1": "D2",
    "Q2": "D4",
    "Q3": "D5",
    "Q4": "D1",
}

SYNTHETIC_ANSWERABLE = [
    {"query_id": "S1", "question": "When do password reset links expire?", "gold": "D1"},
    {"query_id": "S2", "question": "Why is my withdrawal under manual review?", "gold": "D2"},
    {"query_id": "S3", "question": "How many months of inactivity before a trading account is archived?", "gold": "D3"},
    {"query_id": "S4", "question": "Can I restore an archived trading account with open positions?", "gold": "D3"},
    {"query_id": "S5", "question": "Are utility bills from 3 months ago valid proof of address?", "gold": "D4"},
]

SYNTHETIC_UNANSWERABLE = [
    {"query_id": "U1", "question": "Do you support Apple Pay?"},
    {"query_id": "U2", "question": "What is the weather in Tokyo right now?"},
    {"query_id": "U3", "question": "Can I trade Bitcoin options on weekends?"},
    {"query_id": "U4", "question": "How do I contact phone support on Sunday?"},
    {"query_id": "U5", "question": "What is the minimum deposit for a VIP account?"},
]


def _evaluate_retrieval(results: List[Dict[str, Any]], gold_map: Dict[str, str]) -> Dict[str, Any]:
    hits_at_1 = 0
    hits_at_3 = 0
    rr_sum = 0.0
    separations: List[float] = []
    per_query: List[Dict[str, Any]] = []

    for entry in results:
        qid = entry["query_id"]
        gold = gold_map[qid]
        ranked_docs = [r["doc_id"] for r in entry["results"]]
        conf1 = entry["results"][0]["confidence"] if entry["results"] else 0.0
        conf2 = entry["results"][1]["confidence"] if len(entry["results"]) > 1 else 0.0
        sep = round(conf1 - conf2, 4)
        separations.append(sep)

        hit1 = int(bool(ranked_docs) and ranked_docs[0] == gold)
        hit3 = int(gold in ranked_docs[:3])
        rr = (1.0 / (ranked_docs.index(gold) + 1)) if gold in ranked_docs[:3] else 0.0

        hits_at_1 += hit1
        hits_at_3 += hit3
        rr_sum += rr
        per_query.append(
            {
                "query_id": qid,
                "gold": gold,
                "top_1": ranked_docs[0] if ranked_docs else None,
                "top_3": ranked_docs[:3],
                "conf_1": conf1,
                "conf_2": conf2,
                "separation": sep,
                "coverage_1": entry["results"][0]["query_coverage"] if entry["results"] else 0.0,
                "hit_1": bool(hit1),
                "hit_3": bool(hit3),
                "rr": round(rr, 4),
            }
        )

    n = max(1, len(results))
    return {
        "count": len(results),
        "hit_at_1": round(hits_at_1 / n, 4),
        "hit_at_3": round(hits_at_3 / n, 4),
        "mrr_at_3": round(rr_sum / n, 4),
        "mean_separation": round(sum(separations) / n, 4),
        "per_query": per_query,
    }


def _compute_token_and_number_groundedness(
    answers: List[Dict[str, Any]],
    retrieval_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    ret_by_qid = {r["query_id"]: {d["doc_id"]: d["chunk_text"] for d in r["results"]} for r in retrieval_results}
    total_tokens = 0
    grounded_tokens = 0
    total_nums = 0
    grounded_nums = 0
    valid_citations = 0
    non_fallback = 0

    for ans in answers:
        if ans["used_fallback"]:
            continue
        non_fallback += 1
        retrieved_ids = set(ans["retrieved_doc_ids"])
        cites = ans["citations"]
        if len(cites) >= 1 and all(c in retrieved_ids for c in cites):
            valid_citations += 1

        cited_text = " ".join(ret_by_qid[ans["query_id"]][c] for c in cites if c in ret_by_qid[ans["query_id"]])
        ans_toks = tokenize(ans["answer"])
        cited_tok_set = set(tokenize(cited_text))
        total_tokens += len(ans_toks)
        grounded_tokens += sum(1 for t in ans_toks if t in cited_tok_set)

        ans_nums = extract_numbers(ans["answer"])
        cited_nums = extract_numbers(cited_text)
        total_nums += len(ans_nums)
        grounded_nums += len(ans_nums.intersection(cited_nums))

    return {
        "non_fallback_count": non_fallback,
        "citation_validity_rate": round(valid_citations / non_fallback, 4) if non_fallback else 1.0,
        "token_groundedness": round(grounded_tokens / total_tokens, 4) if total_tokens else 1.0,
        "numeric_groundedness": round(grounded_nums / total_nums, 4) if total_nums else 1.0,
        "total_tokens_checked": total_tokens,
        "total_numbers_checked": total_nums,
    }


def _evaluate_validation_gate(kb_path: Path) -> Dict[str, Any]:
    index_data = load_or_build_index(kb_path, use_cache=False)
    state = build_retriever(index_data)

    # 1. Adversarial cases (all must fail validation and be converted to fallback)
    adv_specs = [
        ("ADV_NO_CITE", "Can support bypass?", "D2", "Support agents cannot bypass a manual review.", []),
        ("ADV_UNRETRIEVED", "Can support bypass?", "D2", "Support agents cannot bypass a manual review.", ["D99"]),
        ("ADV_BAD_NUM", "When do links expire?", "D1", "Password reset links expire after 90 minutes.", ["D1"]),
        ("ADV_FAKE_LEVERAGE", "What leverage on forex?", "D5", "Forex leverage is 1:500 for all accounts.", ["D5"]),
        ("ADV_BAD_CLAIM", "Is screenshot accepted?", "D4", "Screenshots are not accepted immediately.", ["D4"]),
        ("ADV_FLIP_NEG", "Is screenshot accepted?", "D4", "Screenshots are accepted.", ["D4"]),
        ("ADV_ADD_NEG", "Can archived accounts be restored?", "D3", "Archived accounts cannot be restored.", ["D3"]),
    ]

    adv_retrieval = run_retrieval(
        [{"query_id": qid, "question": q} for qid, q, _, _, _ in adv_specs],
        state,
        top_k=3,
    )
    adv_ret_by_qid = {r["query_id"]: r for r in adv_retrieval}
    adv_drafts = [
        {
            "query_id": qid,
            "question": q,
            "retrieved_doc_ids": [r["doc_id"] for r in adv_ret_by_qid[qid]["results"]],
            "answer": ans_text,
            "citations": cites,
            "used_fallback": False,
        }
        for qid, q, _, ans_text, cites in adv_specs
    ]
    final_adv, adv_report = enforce_validation_gate(adv_drafts, adv_retrieval)

    caught = sum(
        1
        for rep, fin in zip(adv_report, final_adv)
        if (rep["passed"] is False and fin["used_fallback"] is True and fin["answer"] == FALLBACK_ANSWER)
    )

    # 2. Valid grounded drafts across D1..D5 (none should be falsely rejected)
    valid_drafts = []
    valid_retrieval = []
    for doc_id in index_data["doc_order"]:
        doc = index_data["doc_map"][doc_id]
        qid = f"VALID_{doc_id}"
        valid_retrieval.append(
            {
                "query_id": qid,
                "question": doc["title"],
                "results": [
                    {
                        "doc_id": doc_id,
                        "title": doc["title"],
                        "chunk_text": doc["text"],
                        "rank": 1,
                    }
                ],
            }
        )
        valid_drafts.append(
            {
                "query_id": qid,
                "question": doc["title"],
                "retrieved_doc_ids": [doc_id],
                "answer": doc["text"],
                "citations": [doc_id],
                "used_fallback": False,
            }
        )
    _, valid_report = enforce_validation_gate(valid_drafts, valid_retrieval)
    false_rejections = sum(1 for r in valid_report if not r["passed"])

    return {
        "adversarial_total": len(adv_specs),
        "adversarial_caught": caught,
        "adversarial_catch_rate": round(caught / len(adv_specs), 4),
        "valid_total": len(valid_drafts),
        "validator_false_rejections": false_rejections,
        "validator_false_rejection_rate": round(false_rejections / len(valid_drafts), 4),
        "adversarial_details": adv_report,
    }


def _evaluate_engineering_checks(kb_path: Path, queries_path: Path) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        no_cache_dir = tmp_path / "no_cache"
        cold_dir = tmp_path / "cold"
        warm_dir = tmp_path / "warm"
        shared_cache = tmp_path / ".cache"

        t0 = time.perf_counter()
        run_pipeline(kb_path, queries_path, out_dir=no_cache_dir, cache_dir=shared_cache, use_cache=False)
        t_no_cache_ms = round((time.perf_counter() - t0) * 1000, 2)

        t1 = time.perf_counter()
        s_cold = run_pipeline(kb_path, queries_path, out_dir=cold_dir, cache_dir=shared_cache, use_cache=True)
        t_cold_ms = round((time.perf_counter() - t1) * 1000, 2)

        t2 = time.perf_counter()
        s_warm = run_pipeline(kb_path, queries_path, out_dir=warm_dir, cache_dir=shared_cache, use_cache=True)
        t_warm_ms = round((time.perf_counter() - t2) * 1000, 2)

        deterministic = all(
            (no_cache_dir / f).read_text(encoding="utf-8")
            == (cold_dir / f).read_text(encoding="utf-8")
            == (warm_dir / f).read_text(encoding="utf-8")
            for f in ("retrieval_results.json", "answers.json", "validation_report.json", "final_responses.json")
        )

        # Edge-case fixture robustness
        edge_cases: Dict[str, bool] = {}

        # Case 1: N < 3 documents
        c1_dir = tmp_path / "edge_tiny"
        c1_dir.mkdir()
        (c1_dir / "kb_documents.json").write_text(
            json.dumps([
                {"doc_id": "T1", "title": "Fees", "text": "Transfer fee is 2 USD."},
                {"doc_id": "T2", "title": "Hours", "text": "Desk opens at 9 AM."},
            ]),
            encoding="utf-8",
        )
        (c1_dir / "queries.json").write_text(
            json.dumps([{"query_id": "TQ1", "question": "What is the transfer fee?"}]),
            encoding="utf-8",
        )
        run_pipeline(c1_dir / "kb_documents.json", c1_dir / "queries.json", out_dir=c1_dir, use_cache=False)
        (c1_dir / "run_summary.md").write_text("# Tiny\n", encoding="utf-8")
        edge_cases["tiny_kb_lt_3"] = len(verify_artifacts(c1_dir)) == 0

        # Case 2: Long multi-paragraph document
        c2_dir = tmp_path / "edge_long"
        c2_dir.mkdir()
        long_text = " ".join(f"General section {i} describes standard onboarding steps." for i in range(1, 25))
        long_text += " Special wire recalls cost 25 USD and take 7 business days."
        (c2_dir / "kb_documents.json").write_text(
            json.dumps([
                {"doc_id": "L1", "title": "Wire recalls", "text": long_text},
                {"doc_id": "L2", "title": "Cards", "text": "Cards expire every 3 years."},
                {"doc_id": "L3", "title": "Login", "text": "Reset links expire in 15 minutes."},
            ]),
            encoding="utf-8",
        )
        (c2_dir / "queries.json").write_text(
            json.dumps([{"query_id": "LQ1", "question": "How much do wire recalls cost?"}]),
            encoding="utf-8",
        )
        run_pipeline(c2_dir / "kb_documents.json", c2_dir / "queries.json", out_dir=c2_dir, use_cache=False)
        (c2_dir / "run_summary.md").write_text("# Long\n", encoding="utf-8")
        c2_ans = json.loads((c2_dir / "answers.json").read_text(encoding="utf-8"))
        edge_cases["long_multi_chunk_doc"] = (
            len(verify_artifacts(c2_dir)) == 0 and c2_ans[0]["citations"] == ["L1"]
        )

        # Case 3: Zero-overlap query
        c3_dir = tmp_path / "edge_zero"
        c3_dir.mkdir()
        (c3_dir / "kb_documents.json").write_text(kb_path.read_text(encoding="utf-8"), encoding="utf-8")
        (c3_dir / "queries.json").write_text(
            json.dumps([{"query_id": "ZQ1", "question": "Quantum flux capacitor telemetry?"}]),
            encoding="utf-8",
        )
        run_pipeline(c3_dir / "kb_documents.json", c3_dir / "queries.json", out_dir=c3_dir, use_cache=False)
        (c3_dir / "run_summary.md").write_text("# Zero\n", encoding="utf-8")
        c3_ans = json.loads((c3_dir / "answers.json").read_text(encoding="utf-8"))
        edge_cases["zero_overlap_query"] = (
            len(verify_artifacts(c3_dir)) == 0
            and c3_ans[0]["used_fallback"] is True
            and c3_ans[0]["answer"] == FALLBACK_ANSWER
        )

        # Case 4: Empty queries.json
        c4_dir = tmp_path / "edge_empty_q"
        c4_dir.mkdir()
        (c4_dir / "kb_documents.json").write_text(kb_path.read_text(encoding="utf-8"), encoding="utf-8")
        (c4_dir / "queries.json").write_text("[]", encoding="utf-8")
        run_pipeline(c4_dir / "kb_documents.json", c4_dir / "queries.json", out_dir=c4_dir, use_cache=False)
        (c4_dir / "run_summary.md").write_text("# Empty\n", encoding="utf-8")
        edge_cases["empty_queries_json"] = len(verify_artifacts(c4_dir)) == 0

    return {
        "deterministic_cache_vs_nocache": deterministic,
        "cold_cache_hit": s_cold["cache_hit"],
        "warm_cache_hit": s_warm["cache_hit"],
        "no_cache_ms": t_no_cache_ms,
        "cold_cache_ms": t_cold_ms,
        "warm_cache_ms": t_warm_ms,
        "edge_case_checks": edge_cases,
        "edge_case_pass_rate": round(sum(edge_cases.values()) / len(edge_cases), 4),
    }


def run_benchmark() -> Dict[str, Any]:
    kb_path = Path("kb_documents.json")
    queries_path = Path("queries.json")

    # 1. Sample fixtures metrics
    sample_retrieval = load_json("retrieval_results.json")
    sample_answers = load_json("answers.json")
    sample_ret_metrics = _evaluate_retrieval(sample_retrieval, SAMPLE_GOLD)
    sample_ground_metrics = _compute_token_and_number_groundedness(sample_answers, sample_retrieval)
    sample_over_refusal = round(
        sum(1 for a in sample_answers if a["used_fallback"]) / max(1, len(sample_answers)),
        4,
    )

    # 2. Synthetic answerable + unanswerable probes against sample KB
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        ans_q_file = tmp_path / "synth_ans.json"
        ans_q_file.write_text(
            json.dumps([{"query_id": q["query_id"], "question": q["question"]} for q in SYNTHETIC_ANSWERABLE]),
            encoding="utf-8",
        )
        ans_out = tmp_path / "ans_out"
        run_pipeline(kb_path, ans_q_file, out_dir=ans_out, use_cache=False)
        synth_ans_ret = load_json(ans_out / "retrieval_results.json")
        synth_ans_answers = load_json(ans_out / "answers.json")
        synth_gold = {q["query_id"]: q["gold"] for q in SYNTHETIC_ANSWERABLE}
        synth_ret_metrics = _evaluate_retrieval(synth_ans_ret, synth_gold)
        synth_ground_metrics = _compute_token_and_number_groundedness(synth_ans_answers, synth_ans_ret)
        synth_over_refusal = round(
            sum(1 for a in synth_ans_answers if a["used_fallback"]) / len(synth_ans_answers),
            4,
        )

        unans_q_file = tmp_path / "synth_unans.json"
        unans_q_file.write_text(json.dumps(SYNTHETIC_UNANSWERABLE), encoding="utf-8")
        unans_out = tmp_path / "unans_out"
        run_pipeline(kb_path, unans_q_file, out_dir=unans_out, use_cache=False)
        unans_ret = load_json(unans_out / "retrieval_results.json")
        unans_answers = load_json(unans_out / "answers.json")

        unans_details = []
        false_positives = 0
        max_unans_conf = 0.0
        for r_entry, a_entry in zip(unans_ret, unans_answers):
            top = r_entry["results"][0]
            max_unans_conf = max(max_unans_conf, top["confidence"])
            is_fp = not a_entry["used_fallback"]
            if is_fp:
                false_positives += 1
            unans_details.append(
                {
                    "query_id": a_entry["query_id"],
                    "question": a_entry["question"],
                    "top_doc": top["doc_id"],
                    "top_conf": top["confidence"],
                    "top_coverage": top["query_coverage"],
                    "matched_terms": top["matched_terms"],
                    "used_fallback": a_entry["used_fallback"],
                }
            )

    # Combined in-KB answerable retrieval metrics (4 sample + 5 synthetic = 9)
    combined_count = sample_ret_metrics["count"] + synth_ret_metrics["count"]
    combined_hit1 = round(
        (
            sample_ret_metrics["hit_at_1"] * sample_ret_metrics["count"]
            + synth_ret_metrics["hit_at_1"] * synth_ret_metrics["count"]
        )
        / combined_count,
        4,
    )
    combined_hit3 = round(
        (
            sample_ret_metrics["hit_at_3"] * sample_ret_metrics["count"]
            + synth_ret_metrics["hit_at_3"] * synth_ret_metrics["count"]
        )
        / combined_count,
        4,
    )

    val_metrics = _evaluate_validation_gate(kb_path)
    eng_metrics = _evaluate_engineering_checks(kb_path, queries_path)

    return {
        "sample_retrieval": sample_ret_metrics,
        "sample_grounding": {**sample_ground_metrics, "over_refusal_rate": sample_over_refusal},
        "synthetic_answerable_retrieval": synth_ret_metrics,
        "synthetic_answerable_grounding": {**synth_ground_metrics, "over_refusal_rate": synth_over_refusal},
        "combined_retrieval": {
            "total_queries": combined_count,
            "hit_at_1": combined_hit1,
            "hit_at_3": combined_hit3,
        },
        "unanswerable_probes": {
            "count": len(SYNTHETIC_UNANSWERABLE),
            "unsupported_answer_count": false_positives,
            "unsupported_answer_rate": round(false_positives / len(SYNTHETIC_UNANSWERABLE), 4),
            "out_of_kb_score_ceiling": round(max_unans_conf, 4),
            "details": unans_details,
        },
        "validation_gate": val_metrics,
        "engineering": eng_metrics,
    }


if __name__ == "__main__":
    report = run_benchmark()
    print(json.dumps(report, indent=2))
