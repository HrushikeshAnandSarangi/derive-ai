"""Stage 2: Title-weighted BM25 retrieval and normalized confidence scoring."""

from __future__ import annotations

from typing import Any, Dict, List, Set

from rank_bm25 import BM25Okapi

from rag_pipeline.tokenizer import tokenize


def _safe_positive_idfs(bm25: BM25Okapi) -> Dict[str, float]:
    """Return non-negative IDF map, guarding against tiny corpora (N <= 2)."""
    positives = [float(v) for v in bm25.idf.values() if v > 0.0]
    fallback_idf = (sum(positives) / len(positives)) if positives else 1.0
    return {
        term: (float(val) if val > 0.0 else 0.25 * fallback_idf)
        for term, val in bm25.idf.items()
    }


def _score_bm25_safe(bm25: BM25Okapi, query_tokens: List[str], corpus_tokens: List[List[str]]) -> List[float]:
    """Compute BM25 scores while guarding against negative IDF collapse on tiny corpora."""
    if not query_tokens or not corpus_tokens:
        return [0.0] * len(corpus_tokens)

    raw_scores = [float(s) for s in bm25.get_scores(query_tokens)]
    if any(s > 0.0 for s in raw_scores):
        return [max(0.0, s) for s in raw_scores]

    # Fallback scoring when corpus is tiny (N <= 2) and all query terms have negative raw IDF
    safe_idfs = _safe_positive_idfs(bm25)
    scores: List[float] = []
    for doc_toks in corpus_tokens:
        if not doc_toks:
            scores.append(0.0)
            continue
        tf_sum = 0.0
        doc_len = len(doc_toks)
        avgdl = bm25.avgdl or 1.0
        for q_tok in query_tokens:
            freq = doc_toks.count(q_tok)
            if freq > 0:
                idf = safe_idfs.get(q_tok, 0.25)
                denom = freq + bm25.k1 * (1.0 - bm25.b + bm25.b * (doc_len / avgdl))
                tf_sum += idf * (freq * (bm25.k1 + 1.0)) / denom
        scores.append(tf_sum)
    return scores


def build_retriever(index_data: Dict[str, Any]) -> Dict[str, Any]:
    """Build separate BM25 indexes for document title (header) and chunk body nodes."""
    doc_order: List[str] = index_data["doc_order"]
    chunk_order: List[str] = index_data["chunk_order"]
    doc_map: Dict[str, Dict[str, Any]] = index_data["doc_map"]
    chunks: Dict[str, Dict[str, Any]] = index_data["chunks"]

    title_corpus = [doc_map[doc_id]["title_tokens"] for doc_id in doc_order]
    body_corpus = [chunks[chunk_id]["body_tokens"] for chunk_id in chunk_order]

    # Ensure BM25Okapi never receives an empty corpus list of empty lists causing zero division
    safe_title_corpus = [toks if toks else ["__empty_title__"] for toks in title_corpus]
    safe_body_corpus = [toks if toks else ["__empty_body__"] for toks in body_corpus]

    bm25_title = BM25Okapi(safe_title_corpus)
    bm25_body = BM25Okapi(safe_body_corpus)

    pos_body_idfs = [float(v) for v in bm25_body.idf.values() if v > 0.0]
    pos_title_idfs = [float(v) for v in bm25_title.idf.values() if v > 0.0]

    return {
        "doc_order": doc_order,
        "doc_index_by_id": {doc_id: idx for idx, doc_id in enumerate(doc_order)},
        "chunk_order": chunk_order,
        "doc_map": doc_map,
        "chunks": chunks,
        "title_corpus": title_corpus,
        "body_corpus": body_corpus,
        "bm25_title": bm25_title,
        "bm25_body": bm25_body,
        "body_idf_map": _safe_positive_idfs(bm25_body),
        "title_idf_map": _safe_positive_idfs(bm25_title),
        "mean_body_idf": (sum(pos_body_idfs) / len(pos_body_idfs)) if pos_body_idfs else 1.0,
        "mean_title_idf": (sum(pos_title_idfs) / len(pos_title_idfs)) if pos_title_idfs else 1.0,
    }


def compute_confidence(
    combined_raw_score: float,
    query_tokens: List[str],
    matched_terms: Set[str],
    retriever_state: Dict[str, Any],
    title_weight: float = 1.5,
    body_weight: float = 1.0,
) -> float:
    """Map unbounded BM25 score + query coverage to a deterministic [0.0, 1.0] confidence."""
    unique_q = list(dict.fromkeys(query_tokens))
    if not unique_q or not matched_terms:
        return 0.0

    body_idf_map: Dict[str, float] = retriever_state["body_idf_map"]
    title_idf_map: Dict[str, float] = retriever_state["title_idf_map"]
    mean_body_idf: float = retriever_state["mean_body_idf"]
    mean_title_idf: float = retriever_state["mean_title_idf"]

    # Ideal score if an average-length document matched all unique query terms in body & title
    ideal_body = sum(body_idf_map.get(tok, mean_body_idf) for tok in unique_q)
    ideal_title = sum(title_idf_map.get(tok, mean_title_idf) for tok in unique_q)
    max_expected = max(1e-9, body_weight * ideal_body + title_weight * ideal_title * 0.5)

    bm25_norm = min(1.0, max(0.0, combined_raw_score) / max_expected)
    coverage = len(matched_terms) / len(unique_q)
    confidence = 0.65 * bm25_norm + 0.35 * coverage
    return round(min(1.0, max(0.0, confidence)), 4)


def retrieve_top_k(
    question: str,
    retriever_state: Dict[str, Any],
    top_k: int = 3,
    title_weight: float = 1.5,
    body_weight: float = 1.0,
) -> List[Dict[str, Any]]:
    """Retrieve top-k unique doc_ids ranked by title-weighted BM25 and confidence."""
    query_tokens = tokenize(question)
    unique_q = set(query_tokens)

    doc_order: List[str] = retriever_state["doc_order"]
    doc_index_by_id: Dict[str, int] = retriever_state["doc_index_by_id"]
    chunk_order: List[str] = retriever_state["chunk_order"]
    doc_map: Dict[str, Dict[str, Any]] = retriever_state["doc_map"]
    chunks: Dict[str, Dict[str, Any]] = retriever_state["chunks"]

    title_scores = _score_bm25_safe(
        retriever_state["bm25_title"], query_tokens, retriever_state["title_corpus"]
    )
    body_scores = _score_bm25_safe(
        retriever_state["bm25_body"], query_tokens, retriever_state["body_corpus"]
    )

    best_by_doc: Dict[str, Dict[str, Any]] = {}

    for chunk_idx, chunk_id in enumerate(chunk_order):
        chunk = chunks[chunk_id]
        doc_id = chunk["doc_id"]
        doc_idx = doc_index_by_id[doc_id]

        t_score = title_scores[doc_idx]
        b_score = body_scores[chunk_idx]
        combined = body_weight * b_score + title_weight * t_score

        doc_title_tokens = set(doc_map[doc_id]["title_tokens"])
        chunk_body_tokens = set(chunk["body_tokens"])
        matched = unique_q.intersection(doc_title_tokens.union(chunk_body_tokens))
        coverage = round(len(matched) / max(1, len(unique_q)), 4) if unique_q else 0.0

        confidence = compute_confidence(
            combined_raw_score=combined,
            query_tokens=query_tokens,
            matched_terms=matched,
            retriever_state=retriever_state,
            title_weight=title_weight,
            body_weight=body_weight,
        )

        candidate = {
            "doc_id": doc_id,
            "chunk_id": chunk_id,
            "title": chunk["title"],
            "chunk_text": chunk["text"],
            "bm25_score": round(combined, 4),
            "title_score": round(t_score, 4),
            "body_score": round(b_score, 4),
            "confidence": confidence,
            "query_coverage": coverage,
            "matched_terms": sorted(matched),
        }

        prev = best_by_doc.get(doc_id)
        if prev is None or (
            candidate["bm25_score"],
            candidate["confidence"],
            candidate["title_score"],
        ) > (
            prev["bm25_score"],
            prev["confidence"],
            prev["title_score"],
        ):
            best_by_doc[doc_id] = candidate

    ranked = sorted(
        best_by_doc.values(),
        key=lambda item: (
            -item["bm25_score"],
            -item["confidence"],
            -item["query_coverage"],
            doc_order.index(item["doc_id"]),
        ),
    )

    limit = min(top_k, len(ranked))
    top_results = ranked[:limit]
    for rank_idx, item in enumerate(top_results, start=1):
        item["rank"] = rank_idx
    return top_results


def run_retrieval(
    queries: List[Dict[str, str]],
    retriever_state: Dict[str, Any],
    top_k: int = 3,
    title_weight: float = 1.5,
    body_weight: float = 1.0,
) -> List[Dict[str, Any]]:
    """Run Stage 2 retrieval across all queries and return retrieval_results payload."""
    outputs: List[Dict[str, Any]] = []
    for query in queries:
        results = retrieve_top_k(
            question=query["question"],
            retriever_state=retriever_state,
            top_k=top_k,
            title_weight=title_weight,
            body_weight=body_weight,
        )
        outputs.append(
            {
                "query_id": query["query_id"],
                "question": query["question"],
                "results": results,
            }
        )
    return outputs
