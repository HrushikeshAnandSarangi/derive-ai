# Design Notes: Offline Replayable RAG Pipeline

## 1. Objective & Constraints
Build a bounded, replayable, local-only Retrieval-Augmented Generation (RAG) pipeline for customer support Q&A that:
- Reads `kb_documents.json` and `queries.json` from disk and supports arbitrary replacement fixtures sharing the same schema.
- Runs deterministically from a clean checkout without proprietary/remote APIs or external data sources.
- Separates **Ingestion & Retrieval**, **Grounded Answer Generation**, and **Answer Validation**, outputting auditable JSON artifacts at each stage.
- Enforces strict grounding: unsupported, weak, or validation-failing answers are converted to `INSUFFICIENT_EVIDENCE` (`used_fallback: true`).

---

## 2. Selected Architecture Stack

| Stage | Selected Option | Key Design Choice |
| :--- | :--- | :--- |
| **Runtime & Dependencies** | **0B** — Python 3.12 + `rank_bm25` (+ `pytest`) | Standard BM25Okapi scoring with minimal, reproducible `requirements.txt`. |
| **Stage 1: Ingestion & Caching** | **1B + KV Cache** — Sentence-aware bounded chunking + content-hashed `.cache/` | Stores `doc_map`, `chunks`, and precomputed tokenized structures keyed by `sha256(kb_documents.json) + config_version`. |
| **Stage 2: Retrieval** | **2B + Title-Node Weighting + Confidence Normalization** | Lowercase + stopword filtering + light suffix normalization; separate `BM25_title` (header/first node) and `BM25_body` (chunk nodes); normalized confidence in `[0.0, 1.0]`. |
| **Stage 3: Generation** | **3B** — Top-Chunk Verbatim Return | Returns the top-scoring chunk verbatim when confidence & query-coverage thresholds pass, or `INSUFFICIENT_EVIDENCE` when weak/missing. |
| **Stage 4: Validation Gate** | **4B** — Structural + Lexical/Numeric/Negation Grounding Gate | Verifies citation presence, retrieved-doc membership, content-token/number containment, and negation consistency; converts failures to fallback. |
| **Stage 5: CLI & Artifacts** | **5A** — Full Deliverable Suite | `main.py`, `validate.py`, `run_summary.md`, `final_responses.json`, and unit test suite. |

---

## 3. Pipeline Data Flow

```mermaid
flowchart LR
    KB["kb_documents.json"] --> S1["Stage 1: Chunking + SHA-256 KV Cache"]
    Q["queries.json"] --> S2["Stage 2: Normalize (2B) + Title-Weighted BM25"]
    S1 --> S2
    S2 --> R["retrieval_results.json (Top 3 + confidence)"]
    R --> S3["Stage 3: Top-Chunk Verbatim Generation (3B)"]
    S3 --> A["answers.json (draft)"]
    A --> S4["Stage 4: Grounding & Citation Gate (4B)"]
    R --> S4
    S4 --> V["validation_report.json"]
    S4 --> AF["answers.json (finalized w/ fallback enforcement)"]
    AF --> F["final_responses.json"]
```

---

## 4. Stage-by-Stage Architecture

### Stage 1: Ingestion, Chunking & Key-Value Caching
- **Chunking:** Documents are split at sentence boundaries and grouped into bounded chunks (e.g., max ~100 words with 1-sentence overlap) while retaining `doc_id`, `title`, and `chunk_index`. For short KB entries (1–3 sentences), the full entry typically forms a single clean chunk; for longer replacement fixtures, bounded chunks prevent long-document dilution.
- **Content-Hashed KV Cache:**
  - Computes `kb_hash = sha256(raw_kb_bytes + chunk_and_tokenizer_config)`.
  - Persists `.cache/kb_index_<kb_hash>.json` containing:
    - `doc_map`: `{doc_id: {title, text, title_tokens, chunk_ids}}`
    - `chunks`: `{chunk_id: {doc_id, title, chunk_index, text, body_tokens}}`
  - Includes a `--no-cache` flag for clean verification runs.

### Stage 2: Normalization, Title-Node Weighting & Confidence Scoring
- **Text Normalization (Option 2B):**
  1. Lowercase and strip punctuation while preserving numbers/alphanumeric tokens.
  2. Filter high-frequency English stopwords (while keeping query/policy-critical negations/numbers accessible for validation).
  3. Apply deterministic light suffix normalization (e.g., `withdrawals` → `withdraw`, `archived` → `archiv`, `acceptable` → `accept`, `pending` → `pend`) so morphological variants match reliably without external NLP downloads.
- **Title-Node Weighting (Doc Header → Chunk Nodes):**
  - Maintain two BM25 indexes:
    - `bm25_title`: indexed over normalized `title` tokens per document node (`doc_id`).
    - `bm25_body`: indexed over normalized `text` tokens per chunk node (`chunk_id`).
  - Combined raw score per chunk:
    $$\text{raw\_score}(q, c) = w_{\text{body}} \cdot \text{BM25}_{\text{body}}(q, c) + w_{\text{title}} \cdot \text{BM25}_{\text{title}}(q, \text{doc}(c))$$
  - Results are deduplicated to **top 3 unique `doc_id`s** (taking each document's highest-scoring chunk) and ranked `1..3`.
- **Normalized Confidence Score (`[0.0, 1.0]`):**
  - Raw BM25 scores are unbounded and vary with corpus size and query length.
  - We compute a bounded confidence score combining normalized BM25 against the query's theoretical maximum BM25 score and query-term coverage ratio, enabling a portable threshold for `INSUFFICIENT_EVIDENCE`.

### Stage 3: Grounded Answer Generation (Option 3B — Top-Chunk Verbatim)
- Selects the rank-1 retrieved chunk if both:
  1. `confidence >= min_confidence_threshold`
  2. Meaningful query-term coverage meets `min_coverage_ratio`
- Formats the grounded answer directly from the retrieved chunk text (preserving exact policy caveats and numbers) and sets `citations = [top_doc_id]`, `used_fallback = false`.
- Otherwise emits `answer = "INSUFFICIENT_EVIDENCE"`, `citations = []`, `used_fallback = true`.

### Stage 4: Answer Validation Gate (Option 4B)
Before finalizing `answers.json` and `final_responses.json`, every draft answer is checked:
1. **Structural & Citation Integrity:**
   - Non-fallback answers must include `>= 1` citation.
   - Every cited `doc_id` must appear in `retrieved_doc_ids` for that query.
   - Fallback answers must have `used_fallback == true` and `citations == []`.
2. **Lexical & Numeric Containment:**
   - All numeric tokens/units (`30`, `6`, `12`, etc.) and non-stopword content tokens in the answer must be grounded in the cited retrieved chunk(s).
3. **Negation Integrity:**
   - Verifies negation tokens (`not`, `cannot`, `never`, `no`) in the answer align with the cited retrieved text so policy prohibitions (e.g., *"cannot bypass"*, *"not accepted"*, *"should not state"*) are never dropped or inverted.
4. **Auto-Fallback Enforcement:**
   - Any query failing validation (`passed = false`) has its answer overwritten to `INSUFFICIENT_EVIDENCE`, `used_fallback = true`, `citations = []`, and its failure reasons logged in `validation_report.json`.

---

## 5. Architectural Tradeoffs Encountered

| Decision Area | Chosen Approach | Alternative Considered | Tradeoff & Rationale |
| :--- | :--- | :--- | :--- |
| **1. Retrieval Engine** | `rank_bm25` (Pure Offline Lexical) | Dense Embeddings (`sentence-transformers`) or Cloud LLM | **Speed & Clean-Checkout Replayability vs. Semantic Paraphrasing:** BM25 runs offline in milliseconds with zero API keys or large model downloads, though it relies on lexical/stem overlap (e.g., *"pending"* vs. *"manual review"* relies on overlapping *"manual"* + *"withdrawal"*). |
| **2. Text Normalization** | Light Rule-Based Suffix Stemming (2B) | Exact word match (2A) or `spacy`/`nltk` lemmatizer | **Portability vs. Linguistic Perfection:** Light deterministic suffix rules fix plural/tense mismatches (`withdrawals`/`withdrawal`, `acceptable`/`accept`) without downloading external corpora, at the minor cost of occasional over-stemming on rare words. |
| **3. Stage 1 Caching** | Content-Hashed (`sha256`) KV Cache | Filename-based cache or No cache | **Safety vs. Zero-Overhead Reuse:** Filename caching breaks when evaluators swap `kb_documents.json` with a new fixture. Hashing the file bytes + tokenizer config gives instant cache hits on repeated runs while guaranteeing automatic invalidation on fixture swaps. |
| **4. Title Weighting** | Separate `BM25_title` (Header Node) + `BM25_body` (Chunk Nodes) | Prepending repeated title tokens into `chunk_0` only | **Length Normalization Accuracy vs. Single-Index Simplicity:** Injecting title words only into `chunk_0` inflates `chunk_0`'s length (causing BM25 length-normalization penalties) and starves later chunks in multi-paragraph replacement docs. Separate field scoring preserves clean length normalization and propagates title relevance to all chunks of a doc. |
| **5. Confidence Thresholding** | Bounded `[0.0, 1.0]` Confidence Score + Query Coverage | Hard raw BM25 score cutoff | **Fixture Portability vs. Simplicity:** Raw BM25 depends on corpus size `N` and query length. Normalizing against theoretical max BM25 makes the fallback threshold resilient when `kb_documents.json` is replaced with larger or smaller fixtures. |
| **6. Answer Generation** | Top-Chunk Verbatim Return (3B) | Extractive Sentence Synthesis (3A) or Generative LLM | **Zero Hallucination vs. Brevity:** Returning the top chunk verbatim guarantees 100% factual fidelity and preserves surrounding policy caveats (e.g., Q3's D5 policy restriction and Q4's D1 email rule), at the minor cost of occasionally including an adjacent sentence from the same chunk (e.g., password link expiry alongside email-loss guidance). |
| **7. Validation Gate** | Lexical + Numeric + Negation Heuristic (4B) | Structural-only check (4A) or NLI Cross-Encoder | **Deterministic Offline Verification vs. Deep Semantic Entailment:** Heuristic containment + negation checking catches fabricated claims/numbers deterministically without GPU/model downloads, though subtle paraphrase mismatches outside verbatim chunks would be flagged conservatively (safe bias toward fallback). |
