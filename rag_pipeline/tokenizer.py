"""Text normalization, light stemming, and feature extraction (Option 2B)."""

from __future__ import annotations

import re
from typing import List, Set

TOKENIZER_VERSION = "2b-v1"

STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "also", "am",
    "an", "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "may", "me", "more", "most", "must", "my",
    "myself", "now", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "usually", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "would", "you", "your", "yours", "yourself", "yourselves",
}

NEGATION_WORDS: Set[str] = {
    "not", "no", "never", "cannot", "can't", "won't", "don't", "doesn't",
    "didn't", "isn't", "aren't", "shouldn't", "mustn't", "couldn't",
    "wouldn't", "neither", "nor",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?")
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|won't|don't|doesn't|didn't|"
    r"isn't|aren't|shouldn't|mustn't|couldn't|wouldn't|neither|nor)\b"
)


def light_stem(token: str) -> str:
    """Apply deterministic light suffix normalization for lexical BM25 recall."""
    if len(token) <= 3 or token.isdigit():
        return token

    word = token
    # Plural normalization
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith(("ches", "shes", "xes", "zes", "ses")) and len(word) > 4:
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        word = word[:-1]

    # Adverb / adjective / verb inflection normalization
    if word.endswith("ly") and len(word) >= 6:
        word = word[:-2]
    elif word.endswith(("able", "ible")) and len(word) >= 7:
        word = word[:-4]
    elif word.endswith("ing") and len(word) >= 6:
        word = word[:-3]
    elif word.endswith("ied") and len(word) >= 5:
        word = word[:-3] + "y"
    elif word.endswith("ed") and not word.endswith("eed") and len(word) >= 5:
        word = word[:-2]

    # Normalize trailing silent 'e' on longer stems (e.g. archive/archived, close/closed)
    if word.endswith("e") and not word.endswith(("ee", "ie", "ye")) and len(word) >= 5:
        word = word[:-1]

    return word


def tokenize(text: str, *, remove_stopwords: bool = True, stem: bool = True) -> List[str]:
    """Tokenize and normalize text into BM25-ready terms."""
    if not text:
        return []

    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: List[str] = []
    for raw in raw_tokens:
        if remove_stopwords and raw in STOPWORDS:
            continue
        tok = light_stem(raw) if stem else raw
        if tok:
            tokens.append(tok)
    return tokens


def extract_numbers(text: str) -> Set[str]:
    """Extract numeric tokens (integers, decimals, percentages) from text."""
    if not text:
        return set()
    return set(_NUMBER_RE.findall(text.lower()))


def extract_negations(text: str) -> Set[str]:
    """Extract explicit negation markers from text."""
    if not text:
        return set()
    return set(_NEGATION_RE.findall(text.lower()))
