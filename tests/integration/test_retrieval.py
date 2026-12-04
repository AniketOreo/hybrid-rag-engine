"""Phase 4: retrieve() in every mode, filters on both branches, and Qdrant RRF vs reference."""
import re
import zlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.filters import build_filter
from app.ingest import ingest_documents, load_folder
from app.main import create_app
from app.retrieval import retrieve
from app.rrf import rrf
from app.schemas import Document
from app.services import Services
from app.sparse import encode_query
from app.store import dense_search, hybrid_search, sparse_search
from tests.fakes import FakeLLM

KB = Path("data/kb")


@pytest.fixture
def kb(services):
    ingest_documents(load_folder(KB), qdrant=services.qdrant, embedder=services.llm,
                     settings=services.settings)
    return services


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_every_mode_returns_final_k(kb, mode):
    result = retrieve("How do I rotate an API key?", mode, services=kb)
    assert len(result.final) == kb.settings.final_k
    assert len(result.candidates) == kb.settings.candidates_k
    assert [h.rank for h in result.final] == list(range(1, 6))
    assert result.timings["embed_ms"] >= 0 and "retrieve_ms" in result.timings


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_category_filter_applies_to_every_result(kb, mode):
    result = retrieve("Which plan includes SSO?", mode, {"category": "billing"}, services=kb)
    assert result.final and {h.category for h in result.candidates} == {"billing"}
    # plans-billing has exactly 5 chunks: a filter on each prefetch fills all 5 slots
    assert len(result.final) == 5


def test_list_filter_and_doc_filter(kb):
    result = retrieve("retry", "hybrid", {"doc_id": ["retries", "errors"]}, services=kb)
    assert {h.doc_id for h in result.candidates} <= {"retries", "errors"}


def test_unknown_filter_key_rejected(kb):
    with pytest.raises(ValueError, match="unknown filter key"):
        retrieve("x", "hybrid", {"author": "me"}, services=kb)


def test_qdrant_rrf_matches_reference(kb):
    s, q = kb.settings, kb.qdrant
    question = "What does ERR_QUOTA_429 mean and what should my client do?"
    vector = kb.llm.embed([question], "RETRIEVAL_QUERY")[0]
    sparse = encode_query(question)
    dense_ids = [h.chunk_id for h in dense_search(q, s, vector, None, 25)]
    sparse_ids = [h.chunk_id for h in sparse_search(q, s, sparse, None, 25)]
    expected = dict(rrf([dense_ids, sparse_ids], k=s.rrf_k))

    fused = hybrid_search(q, s, vector, sparse, None, limit=50, prefetch_limit=25)
    assert {h.chunk_id for h in fused} == set(expected)          # the whole union
    for hit in fused:
        assert hit.score == pytest.approx(expected[hit.chunk_id], rel=1e-6)
    assert [h.score for h in fused] == sorted((h.score for h in fused), reverse=True)


def test_debug_returns_both_branches(kb):
    plain = retrieve("webhook signature", "hybrid", services=kb)
    assert plain.dense_hits is None and plain.sparse_hits is None
    debug = retrieve("webhook signature", "hybrid", services=kb, debug=True)
    assert len(debug.dense_hits) == 25 and debug.sparse_hits
    assert "debug_ms" in debug.timings


def test_reusing_query_vector_skips_embedding(kb):
    vector = kb.llm.embed(["rate limits"], "RETRIEVAL_QUERY")[0]
    calls = len(kb.llm.embed_calls)
    result = retrieve("rate limits", "hybrid", services=kb, query_vector=vector)
    assert len(kb.llm.embed_calls) == calls and "embed_ms" not in result.timings
    assert "query_vector" not in result.model_dump()               # never sent to clients


def test_question_without_keywords_falls_back_to_dense(kb):
    result = retrieve("what is the", "hybrid", services=kb)
    assert result.notes and len(result.final) == 5


def test_hybrid_rerank_needs_reranker(kb):
    with pytest.raises(ValueError, match="reranker is not loaded"):
        retrieve("x", "hybrid_rerank", services=kb)


class CodeBlindLLM(FakeLLM):
    """Like an embedding model that has never seen an error code: identifiers containing
    digits or underscores contribute nothing to the vector."""

    def embed(self, texts, task_type):
        self.embed_calls.append((len(texts), task_type))
        out = []
        for text in texts:
            v = np.full(self.dim, 0.01, dtype=np.float32)
            for tok in re.findall(r"[a-z0-9_]+", text.lower()):
                if "_" not in tok and not any(ch.isdigit() for ch in tok):
                    v[zlib.crc32(tok.encode()) % self.dim] += 1.0
            out.append((v / np.linalg.norm(v)).tolist())
        return out


def test_hybrid_finds_exact_code_that_dense_misses(settings, qdrant):
    llm = CodeBlindLLM()
    services = Services(settings=settings, qdrant=qdrant, llm=llm)
    docs = [Document(doc_id="zeta", category="api", title="Zeta",
                     text="# Zeta\n\n## Codes\n\nERR_ZETA_77 means the widget froze.")]
    for i in range(8):   # long, varied distractors
        words = " ".join(f"word{i}x{j} topic{j}" for j in range(60))
        docs.append(Document(doc_id=f"other-{i}", category="api", title=f"Other {i}",
                             text=f"# Other {i}\n\n## Part\n\n{words}"))
    ingest_documents(docs, qdrant=qdrant, embedder=llm, settings=settings)

    dense = retrieve("ERR_ZETA_77", "dense", services=services)
    hybrid = retrieve("ERR_ZETA_77", "hybrid", services=services)
    assert "zeta" not in {h.doc_id for h in dense.final}          # meaning search misses it
    assert hybrid.final[0].doc_id == "zeta"                        # keyword branch rescues it


# ---------------------------------------------------------------- API

@pytest.fixture
def api(kb):
    with TestClient(create_app(kb)) as client:
        yield client


def test_api_search(api):
    r = api.post("/search", json={"question": "Which plan includes SSO?",
                                  "filters": {"category": "billing"}, "debug": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["mode"] == "hybrid" and len(body["final"]) == 5
    assert body["dense_hits"] and "query_vector" not in body


@pytest.mark.parametrize("payload, status", [
    ({"question": "x", "filters": {"author": "me"}}, 422),
    ({"question": "   "}, 422),
    ({"question": "x", "mode": "magic"}, 422),
    ({"question": "x", "mode": "hybrid_rerank"}, 400),
])
def test_api_search_rejects_bad_requests(api, payload, status):
    assert api.post("/search", json=payload).status_code == status


def test_equal_scores_always_come_back_in_the_same_order():
    from types import SimpleNamespace as NS

    from app.store import hits_from_points

    payload = {"doc_id": "d", "source": "s", "category": "c", "title": "t", "heading_path": [],
               "text": "x"}
    a, b, c = (NS(id=i, score=s, payload=payload) for i, s in (("a", 0.5), ("b", 0.5), ("c", 0.9)))
    for order in ([a, b, c], [c, b, a]):
        assert [(h.chunk_id, h.rank) for h in hits_from_points(order)] == [("c", 1), ("a", 2), ("b", 3)]
