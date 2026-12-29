"""Semantic cache: reuse an answer when a new question means the same as an earlier one.

A wrong hit is worse than a miss: a miss costs a second, a wrong hit answers a different
question. So a hit needs all three:
  1. the same cache key (filters, mode, document version, models, prompt and settings)
  2. cosine similarity >= cache_threshold
  3. the same specifics: identifiers, numbers and contrast words (see `specifics`)
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.conflicts import CONFLICT_PROMPT
from app.prompts import SYSTEM_PROMPT
from app.schemas import Citation, Conflict, Mode, QueryResponse
from app.sparse import TOKEN
from app.store import get_meta

NEIGHBOURS = 5      # the closest question may fail the specifics check while the next passes
NAMESPACE = uuid.UUID("6f1c1c0e-5a0b-4f0e-9a51-6d0a3f3f7c07")

# Swapping one of these for another flips the answer but barely moves the embedding
CONTRAST = frozenset("""
not no never without except only
default minimum maximum min max
enable disable create delete add remove start stop block
upgrade downgrade increase decrease raise lower
before after first last old new more less
""".split())


def specifics(question: str) -> set[str]:
    """Words that must match exactly: identifiers, numbers and contrast words."""
    text = re.sub(r"n['\u2019]t\b", " not", question.lower())
    return {t for t in TOKEN.findall(text)
            if t in CONTRAST or "_" in t or any(ch.isdigit() for ch in t)}


def cache_key(client: QdrantClient, s: Settings, mode: Mode, filters: dict | None,
              check_conflicts: bool = False) -> str:
    """Everything besides the question that can change an answer, as one hash.

    Compute it before retrieval: if an ingest finishes while an answer is being written, the
    answer is stored under the old document version and never served.
    """
    norm = {k: sorted({v} if isinstance(v, str) else set(v)) for k, v in (filters or {}).items()}
    parts = [norm, mode, get_meta(client, s).get("corpus_version", 0), SYSTEM_PROMPT,
             s.gen_model, s.embed_model, s.embed_dim, s.candidates_k, s.final_k, s.rrf_k,
             s.reranker_model if mode == "hybrid_rerank" else None]
    if check_conflicts:     # a plain answer was never checked, so it can't be reused for this
        parts.append(CONFLICT_PROMPT)
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:32]


def lookup(client: QdrantClient, s: Settings, key: str, question: str,
           vector: list[float]) -> tuple[dict, float] | None:
    """The stored payload and its similarity, or None."""
    oldest = time.time() - s.cache_ttl_days * 86400
    res = client.query_points(
        s.cache_collection, query=vector, limit=NEIGHBOURS, score_threshold=s.cache_threshold,
        with_payload=True,
        query_filter=models.Filter(must=[
            models.FieldCondition(key="key", match=models.MatchValue(value=key)),
            models.FieldCondition(key="created_at", range=models.Range(gte=oldest))]))
    wanted = specifics(question)
    for p in res.points:
        if specifics(p.payload["question"]) == wanted:
            return p.payload, float(p.score)
    return None


def store(client: QdrantClient, s: Settings, key: str, question: str, vector: list[float],
          response: QueryResponse) -> None:
    """Keeps only answers with citations, never "I don't know" or an unverified answer."""
    if not response.answerable or not response.citations:
        return
    client.upsert(s.cache_collection, wait=True, points=[models.PointStruct(
        id=str(uuid.uuid5(NAMESPACE, f"{key}:{question.lower()}")), vector=vector,
        payload={"key": key, "question": question, "answer": response.answer,
                 "citations": [c.model_dump() for c in response.citations],
                 "conflicts": [c.model_dump() for c in response.conflicts],
                 "created_at": time.time()})])


def from_payload(payload: dict, similarity: float, mode: Mode,
                 latency: dict[str, float]) -> QueryResponse:
    return QueryResponse(answer=payload["answer"], answerable=True, cache_hit=True, mode=mode,
                         citations=[Citation(**c) for c in payload["citations"]],
                         conflicts=[Conflict(**c) for c in payload.get("conflicts", [])],
                         latency_ms=latency,
                         notes=[f"reused an earlier answer (similarity {similarity:.3f})"])


def clear(client: QdrantClient, s: Settings) -> None:
    client.delete(s.cache_collection, wait=True,
                  points_selector=models.FilterSelector(filter=models.Filter()))
