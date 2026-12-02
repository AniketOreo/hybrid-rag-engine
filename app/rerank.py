"""Local cross-encoder reranking with FlashRank (ONNX on CPU, no API key).

Dense and BM25 search compare a question and a chunk that were encoded separately
(bi-encoder). A cross-encoder reads the question and the chunk together and scores how well
the chunk answers it: more accurate, but too slow for the whole library, so it only
re-orders the top candidates.
"""
from __future__ import annotations

from typing import Protocol

from app.schemas import Hit


class Reranker(Protocol):
    model_name: str

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]: ...


def passage_text(hit: Hit) -> str:
    """The breadcrumb gives the cross-encoder the same context the embedding had."""
    return f"{hit.breadcrumb}\n\n{hit.text}"


def apply_scores(hits: list[Hit], scores: dict[str, float], top_n: int) -> list[Hit]:
    """Sort hits by reranker score; keep the first top_n with new ranks and prev_rank."""
    ordered = sorted(hits, key=lambda h: scores[h.chunk_id], reverse=True)[:top_n]
    return [h.model_copy(update={"rerank_score": scores[h.chunk_id], "prev_rank": h.rank,
                                 "rank": i})
            for i, h in enumerate(ordered, start=1)]


class FlashRankReranker:
    def __init__(self, model_name: str, cache_dir: str = "models", max_length: int = 512,
                 ranker=None):
        """Load the model once at startup; pass `ranker` to inject a stub in tests."""
        self.model_name = model_name
        if ranker is None:
            from flashrank import Ranker
            ranker = Ranker(model_name=model_name, cache_dir=cache_dir, max_length=max_length,
                            log_level="WARNING")
        self.ranker = ranker

    def rerank(self, query: str, hits: list[Hit], top_n: int = 5) -> list[Hit]:
        """Scores each (question, passage) pair on its own.

        FlashRank pads a batch to its longest passage. Measured on this corpus, that made
        reranking 25 passages ~5.7x slower (4.8 s vs 0.84 s for MiniLM-L-12, since attention
        cost grows with the square of length) and changed scores by up to 0.07-0.14 depending
        on which passages shared the batch. One pair at a time has no padding, so each score
        depends only on its own question and passage.
        """
        if not hits:
            return []
        from flashrank import RerankRequest

        scores = {}
        for h in hits:
            result = self.ranker.rerank(RerankRequest(
                query=query, passages=[{"id": h.chunk_id, "text": passage_text(h)}]))
            scores[h.chunk_id] = float(result[0]["score"])
        return apply_scores(hits, scores, top_n)
