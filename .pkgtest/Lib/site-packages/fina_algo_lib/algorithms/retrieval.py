"""G01 Retrieval & Ranking algorithms."""

from __future__ import annotations

import math
from collections import Counter


def bm25_score(
    query_tokens: list[str],
    doc_tokens: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
    avgdl: float | None = None,
    n_docs: int = 1,
    df: dict[str, int] | None = None,
) -> float:
    """Rule G01.bm25: score a document with BM25."""
    if not query_tokens or not doc_tokens:
        return 0.0
    avgdl = avgdl or float(len(doc_tokens))
    term_freq = Counter(doc_tokens)
    score = 0.0
    for token in query_tokens:
        f = term_freq.get(token, 0)
        if f == 0:
            continue
        doc_freq = (df or {}).get(token, 1)
        idf = math.log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
        norm = f + k1 * (1 - b + b * (len(doc_tokens) / avgdl))
        score += idf * ((f * (k1 + 1)) / norm)
    return score


def rrf_fuse(rank_lists: list[list[str]], *, k: int = 60) -> list[tuple[str, float]]:
    """Rule G01.rrf: reciprocal rank fusion across ranked lists."""
    scores: dict[str, float] = {}
    for ranked in rank_lists:
        for idx, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + idx)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Rule G01.cosine: cosine similarity for dense vectors."""
    if len(a) != len(b) or not a:
        raise ValueError("Vectors must be non-empty and same length")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def cross_encoder_overlap_score(query_tokens: list[str], doc_tokens: list[str]) -> float:
    """Rule G01.cross_encoder: deterministic token-overlap proxy score."""
    if not query_tokens:
        return 0.0
    q = set(query_tokens)
    d = set(doc_tokens)
    overlap = len(q & d)
    return overlap / len(q)