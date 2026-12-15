# Run Summary

## 1. Retrieval Method Chosen
We used **title-weighted Okapi BM25** (`rank_bm25.BM25Okapi`) over a two-level document-to-chunk representation:
- **Stage 1 (Ingestion & Caching):** Documents are split at sentence boundaries into bounded chunks (`max_words=100`, `overlap_sentences=1`) and persisted in a content-hashed (`sha256`) key-value cache under `.cache/` so identical KBs load instantaneously while fixture replacements invalidate automatically.
- **Stage 2 (Normalization & Scoring):** Queries and chunks undergo lowercase tokenization, stopword removal, and deterministic light suffix normalization (`withdrawals` → `withdrawal`, `manually` → `manual`, `acceptable` → `accept`, `archived` → `archiv`). Separate BM25 indexes score the **document title node** (`weight=1.5`) and **chunk body nodes** (`weight=1.0`), deduplicating to the top 3 unique `doc_id`s per query and mapping scores to a bounded `[0.0, 1.0]` confidence score paired with query-term coverage.

---

## 2. Speed vs. Quality Tradeoff
- **Tradeoff:** Choosing **pure offline BM25 + top-chunk verbatim return (3B)** over dense neural embeddings + generative LLM synthesis.
- **What we gained:** Sub-second, 100% deterministic execution from a clean checkout with zero API keys, zero network calls, zero hallucination risk, and strict preservation of policy caveats and numbers.
- **What we gave up:** Pure lexical matching cannot automatically bridge pure synonyms that share no stem (e.g., *"pending"* vs. *"manual review"*, or *"forex"* vs. *"instrument category"*), and returning the winning chunk verbatim can include adjacent sentences from the same short policy entry (e.g., `D1` includes the 30-minute link expiry sentence alongside the lost-email instruction).

---

## 3. Hardest Sample Query Analysis
**Hardest sample query: `Q3` — *"What leverage do you offer on forex?"***
- **Why it is hard:**
  1. **Lexical gap (`1/3` coverage):** Only `"leverage"` appears in `D5`; `"offer"` and `"forex"` do not appear anywhere in `D5` (which uses `"instrument category"` instead of `"forex"`).
  2. **Policy trap (incomplete numeric answer):** Unlike `Q1`, `Q2`, and `Q4`, the knowledge base intentionally does **not** state a forex leverage ratio. `D5` explicitly instructs support *not* to state a single universal leverage value unless it is present in the policy document for that user segment. A generative system without strict grounding can easily hallucinate a common ratio (e.g., `1:500`). Under `min_confidence=0.35`, `min_coverage=0.30`, and `min_matched_terms=2` (which blocks single-term title-noun false positives), our pipeline retrieves `D5` at rank 1 (`confidence=0.4957`) and safely returns `INSUFFICIENT_EVIDENCE` because only 1 query term (`"leverag"`) matches and no forex leverage policy figure exists in the KB.

---

## 4. Top-3 Retrieval Comparison (Stretch Aid)

| Query | Rank 1 (`doc_id` / `confidence` / `bm25`) | Rank 2 (`doc_id` / `confidence` / `bm25`) | Rank 3 (`doc_id` / `confidence` / `bm25`) | Final Status |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** (`withdrawal pending / approve manually`) | `D2` (`0.3906` / `4.5535`) | `D5` (`0.0629` / `0.2448`) | `D1` (`0.0624` / `0.2351`) | Grounded (`[D2]`) |
| **Q2** (`screenshot proof of address acceptable`) | `D4` (`0.6182` / `7.1045`) | `D1` (`0.0665` / `0.3190`) | `D2` (`0.0000` / `0.0000`) | Grounded (`[D4]`) |
| **Q3** (`leverage offer forex`) | `D5` (`0.4957` / `3.2736`) | `D1` (`0.0000` / `0.0000`) | `D2` (`0.0000` / `0.0000`) | Safe Fallback (`INSUFFICIENT_EVIDENCE`) |
| **Q4** (`lost access email cannot reset password`) | `D1` (`0.8585` / `9.3285`) | `D2` (`0.0781` / `0.3255`) | `D3` (`0.0000` / `0.0000`) | Grounded (`[D1]`) |
