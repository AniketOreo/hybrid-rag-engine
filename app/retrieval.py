"""retrieve(): the single retrieval path used by the API, the eval harness and the demo.

Modes
  dense          dense search, top candidates_k -> first final_k
  hybrid         Qdrant RRF fusion of dense + BM25, top candidates_k -> first final_k
  hybrid_rerank  hybrid candidates, then the FlashRank cross-encoder picks final_k
"""
from __future__ import annotations

from time import perf_counter

from app.errors import BadRequest
from app.filters import build_filter
from app.schemas import Mode, RetrievalResult
from app.services import Services
from app.sparse import encode_query
from app.store import dense_search, hybrid_search, sparse_search


def elapsed_ms(start: float) -> float:
    return round((perf_counter() - start) * 1000, 1)


def retrieve(question: str, mode: Mode = "hybrid", filters: dict | None = None, *,
             services: Services, debug: bool = False,
             query_vector: list[float] | None = None) -> RetrievalResult:
    """Pass query_vector to reuse an embedding already made (the cache lookup does this)."""
    s, qdrant = services.settings, services.qdrant
    if mode == "hybrid_rerank" and services.reranker is None:
        raise BadRequest("mode 'hybrid_rerank' is unavailable: the reranker is not loaded")
    flt = build_filter(filters)
    timings: dict[str, float] = {}
    notes: list[str] = []
    started = perf_counter()

    if query_vector is None:
        t = perf_counter()
        query_vector = services.llm.embed([question], "RETRIEVAL_QUERY")[0]
        timings["embed_ms"] = elapsed_ms(t)
    sparse = encode_query(question)

    t = perf_counter()
    if mode == "dense":
        candidates = dense_search(qdrant, s, query_vector, flt, s.candidates_k)
    elif not sparse.indices:
        notes.append("question has no searchable keywords; used dense search only")
        candidates = dense_search(qdrant, s, query_vector, flt, s.candidates_k)
    else:
        candidates = hybrid_search(qdrant, s, query_vector, sparse, flt, s.candidates_k)
    timings["retrieve_ms"] = elapsed_ms(t)

    if mode == "hybrid_rerank":
        # CPU-bound. The API's endpoints are plain `def`, so FastAPI already runs this in a
        # worker thread and the event loop stays free for other requests.
        t = perf_counter()
        final = services.reranker.rerank(question, candidates, s.final_k)
        timings["rerank_ms"] = elapsed_ms(t)
    else:
        final = candidates[:s.final_k]

    dense_hits = sparse_hits = None
    if debug:  # the two branches before fusion, for the "show the work" trace
        t = perf_counter()
        dense_hits = dense_search(qdrant, s, query_vector, flt, s.candidates_k)
        sparse_hits = sparse_search(qdrant, s, sparse, flt, s.candidates_k)
        timings["debug_ms"] = elapsed_ms(t)

    timings["total_ms"] = elapsed_ms(started)
    return RetrievalResult(question=question, mode=mode, filters=filters, final=final,
                           candidates=candidates, dense_hits=dense_hits,
                           sparse_hits=sparse_hits, timings=timings, notes=notes,
                           query_vector=query_vector)
