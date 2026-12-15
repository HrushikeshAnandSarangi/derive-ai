"""Stage 1: Knowledge base ingestion, bounded chunking, and SHA-256 KV caching."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from rag_pipeline.tokenizer import TOKENIZER_VERSION, tokenize

INGEST_CONFIG_VERSION = "1b-v1"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def validate_kb_documents(docs: Any) -> List[Dict[str, str]]:
    """Validate knowledge base schema and ensure unique document IDs."""
    if not isinstance(docs, list) or len(docs) == 0:
        raise ValueError("kb_documents.json must be a non-empty JSON list.")

    seen_ids = set()
    validated: List[Dict[str, str]] = []
    for idx, item in enumerate(docs):
        if not isinstance(item, dict):
            raise ValueError(f"KB entry at index {idx} must be a JSON object.")
        doc_id = item.get("doc_id")
        title = item.get("title")
        text = item.get("text")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"KB entry at index {idx} is missing a valid 'doc_id'.")
        if not isinstance(title, str) or not isinstance(text, str):
            raise ValueError(f"KB entry '{doc_id}' must have string 'title' and 'text'.")
        if not title.strip() and not text.strip():
            raise ValueError(f"KB entry '{doc_id}' cannot have both empty 'title' and 'text'.")
        if doc_id in seen_ids:
            raise ValueError(f"Duplicate doc_id found in kb_documents.json: '{doc_id}'.")
        seen_ids.add(doc_id)
        validated.append(
            {
                "doc_id": doc_id.strip(),
                "title": title.strip(),
                "text": text.strip(),
            }
        )
    return validated


def validate_queries(queries: Any) -> List[Dict[str, str]]:
    """Validate queries.json schema and ensure unique query IDs."""
    if not isinstance(queries, list):
        raise ValueError("queries.json must be a JSON list.")

    seen_ids = set()
    validated: List[Dict[str, str]] = []
    for idx, item in enumerate(queries):
        if not isinstance(item, dict):
            raise ValueError(f"Query entry at index {idx} must be a JSON object.")
        query_id = item.get("query_id")
        question = item.get("question")
        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError(f"Query entry at index {idx} is missing a valid 'query_id'.")
        if not isinstance(question, str):
            raise ValueError(f"Query '{query_id}' must have a string 'question'.")
        if query_id in seen_ids:
            raise ValueError(f"Duplicate query_id found in queries.json: '{query_id}'.")
        seen_ids.add(query_id)
        validated.append(
            {
                "query_id": query_id.strip(),
                "question": question.strip(),
            }
        )
    return validated


def split_sentences(text: str) -> List[str]:
    """Split text into clean sentences while preserving decimal numbers."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    return parts if parts else [cleaned]


def chunk_document(
    doc: Dict[str, str],
    max_words: int = 100,
    overlap_sentences: int = 1,
) -> List[Dict[str, Any]]:
    """Split a KB document into bounded, sentence-aware chunks (Option 1B)."""
    if max_words <= 0:
        raise ValueError("max_words must be positive.")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences cannot be negative.")

    doc_id = doc["doc_id"]
    title = doc["title"]
    text = doc["text"]
    sentences = split_sentences(text)

    if not sentences:
        return [
            {
                "chunk_id": f"{doc_id}#0",
                "doc_id": doc_id,
                "title": title,
                "chunk_index": 0,
                "text": "",
                "body_tokens": [],
            }
        ]

    chunks: List[Dict[str, Any]] = []
    start = 0
    chunk_idx = 0

    while start < len(sentences):
        current_sents: List[str] = []
        word_count = 0
        cursor = start

        while cursor < len(sentences):
            sent = sentences[cursor]
            sent_words = len(sent.split())
            if current_sents and (word_count + sent_words > max_words):
                break
            current_sents.append(sent)
            word_count += sent_words
            cursor += 1

        chunk_text = " ".join(current_sents)
        chunks.append(
            {
                "chunk_id": f"{doc_id}#{chunk_idx}",
                "doc_id": doc_id,
                "title": title,
                "chunk_index": chunk_idx,
                "text": chunk_text,
                "body_tokens": tokenize(chunk_text),
            }
        )
        chunk_idx += 1

        if cursor >= len(sentences):
            break

        next_start = max(start + 1, cursor - overlap_sentences)
        start = next_start

    return chunks


def compute_kb_hash(kb_path: Path, max_words: int = 100, overlap_sentences: int = 1) -> str:
    """Compute a content-addressed SHA-256 hash over KB bytes and chunk/tokenizer config."""
    hasher = hashlib.sha256()
    hasher.update(kb_path.read_bytes())
    config_payload = json.dumps(
        {
            "ingest_version": INGEST_CONFIG_VERSION,
            "tokenizer_version": TOKENIZER_VERSION,
            "max_words": max_words,
            "overlap_sentences": overlap_sentences,
        },
        sort_keys=True,
    ).encode("utf-8")
    hasher.update(config_payload)
    return hasher.hexdigest()


def load_or_build_index(
    kb_path: str | Path,
    cache_dir: str | Path = ".cache",
    use_cache: bool = True,
    max_words: int = 100,
    overlap_sentences: int = 1,
) -> Dict[str, Any]:
    """Load Stage 1 KV cache on matching SHA-256 hash, or ingest & persist fresh index."""
    kb_file = Path(kb_path)
    if not kb_file.exists():
        raise FileNotFoundError(f"Knowledge base file not found: {kb_file}")

    kb_hash = compute_kb_hash(kb_file, max_words=max_words, overlap_sentences=overlap_sentences)
    cache_root = Path(cache_dir)
    cache_file = cache_root / f"kb_index_{kb_hash[:16]}.json"

    if use_cache and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("kb_hash") == kb_hash:
            cached["cache_hit"] = True
            return cached

    raw_docs = json.loads(kb_file.read_text(encoding="utf-8"))
    docs = validate_kb_documents(raw_docs)

    doc_map: Dict[str, Dict[str, Any]] = {}
    chunks: Dict[str, Dict[str, Any]] = {}
    chunk_order: List[str] = []
    doc_order: List[str] = []

    for doc in docs:
        doc_id = doc["doc_id"]
        doc_chunks = chunk_document(doc, max_words=max_words, overlap_sentences=overlap_sentences)
        chunk_ids = [c["chunk_id"] for c in doc_chunks]
        doc_map[doc_id] = {
            "doc_id": doc_id,
            "title": doc["title"],
            "text": doc["text"],
            "title_tokens": tokenize(doc["title"]),
            "chunk_ids": chunk_ids,
        }
        doc_order.append(doc_id)
        for chunk in doc_chunks:
            chunks[chunk["chunk_id"]] = chunk
            chunk_order.append(chunk["chunk_id"])

    index_data: Dict[str, Any] = {
        "kb_hash": kb_hash,
        "doc_order": doc_order,
        "chunk_order": chunk_order,
        "doc_map": doc_map,
        "chunks": chunks,
        "cache_hit": False,
    }

    if use_cache:
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(index_data, indent=2), encoding="utf-8")

    return index_data
