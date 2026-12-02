"""Phase 5: the hybrid_rerank mode end to end (fake Gemini, fake reranker)."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.ingest import ingest_documents, load_folder
from app.main import create_app
from app.retrieval import retrieve
from app.services import Services
from tests.fakes import FakeReranker


@pytest.fixture
def rr(settings, qdrant, fake_llm):
    services = Services(settings=settings, qdrant=qdrant, llm=fake_llm, reranker=FakeReranker())
    ingest_documents(load_folder(Path("data/kb")), qdrant=qdrant, embedder=fake_llm,
                     settings=settings)
    return services


def test_hybrid_rerank_picks_five_from_the_candidates(rr):
    result = retrieve("How long is an Idempotency-Key stored?", "hybrid_rerank", services=rr)
    assert len(result.candidates) == 25 and len(result.final) == 5
    candidate_ids = {h.chunk_id for h in result.candidates}
    assert {h.chunk_id for h in result.final} <= candidate_ids
    assert [h.rank for h in result.final] == [1, 2, 3, 4, 5]
    assert all(h.prev_rank is not None and h.rerank_score is not None for h in result.final)
    assert "rerank_ms" in result.timings
    assert rr.reranker.calls == 1


def test_other_modes_do_not_call_the_reranker(rr):
    retrieve("rate limits", "hybrid", services=rr)
    retrieve("rate limits", "dense", services=rr)
    assert rr.reranker.calls == 0


def test_rerank_respects_filters(rr):
    result = retrieve("which plan has sso", "hybrid_rerank", {"category": "billing"}, services=rr)
    assert {h.category for h in result.final} == {"billing"}


def test_api_hybrid_rerank(rr):
    with TestClient(create_app(rr)) as client:
        r = client.post("/search", json={"question": "verify webhook signature",
                                         "mode": "hybrid_rerank"})
        assert r.status_code == 200, r.text
        final = r.json()["final"]
        assert len(final) == 5 and final[0]["prev_rank"] >= 1
        assert client.get("/health").json()["reranker"] == "fake-reranker"
