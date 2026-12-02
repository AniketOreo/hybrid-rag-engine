"""Reciprocal Rank Fusion, textbook form (Cormack et al., 2009).

Each ranked list gives an item 1 / (k + rank) points, with rank starting at 1 and k = 60.
Only positions matter, so lists whose scores live on different scales (cosine vs BM25)
can be combined without tuning weights.

Qdrant's built-in RRF counts positions from 0 and defaults to k = 2. Its score is
1 / (k_qdrant + position), so k_qdrant = k + 1 gives exactly the textbook formula.
This module is the reference the hybrid query is tested against, and it builds debug traces.
"""
from __future__ import annotations

from collections import defaultdict

RRF_K = 60


def qdrant_rrf_k(k: int = RRF_K) -> int:
    return k + 1


def rrf(ranked_lists: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
