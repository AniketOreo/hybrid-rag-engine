"""Phase 2: ingest into in-memory Qdrant with a fake embedder, directly and through the API."""
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import models

from app.ingest import ingest_documents, load_folder, resolve_ingest_path
from app.main import create_app
from app.schemas import Document
from app.store import count_points, get_meta

KB = Path("data/kb")


def ingest_kb(services):
    return ingest_documents(load_folder(KB), qdrant=services.qdrant, embedder=services.llm,
                            settings=services.settings)


def test_ingest_stores_every_chunk_with_full_payload(services):
    result = ingest_kb(services)
    assert result.documents == 10
    assert count_points(services.qdrant, services.settings) == result.chunks

    points, _ = services.qdrant.scroll(services.settings.collection, limit=500,
                                       with_payload=True, with_vectors=True)
    for p in points:
        assert set(p.payload) >= {"doc_id", "source", "category", "title", "heading_path",
                                  "chunk_index", "text", "token_count"}
        assert p.payload["source"].startswith("data/kb/")
        dense = p.vector["dense"]
        assert len(dense) == 768 and np.isclose(np.linalg.norm(dense), 1.0, atol=1e-4)


def test_embeddings_use_document_task_type(services):
    ingest_kb(services)
    assert {task for _, task in services.llm.embed_calls} == {"RETRIEVAL_DOCUMENT"}


def test_reingest_replaces_instead_of_duplicating(services):
    first = ingest_kb(services)
    second = ingest_kb(services)
    assert count_points(services.qdrant, services.settings) == first.chunks == second.chunks
    assert (first.corpus_version, second.corpus_version) == (1, 2)
    assert get_meta(services.qdrant, services.settings)["corpus_version"] == 2


def test_reingest_reuses_vectors_of_unchanged_chunks(services):
    first = ingest_kb(services)
    calls_after_first = len(services.llm.embed_calls)
    second = ingest_kb(services)
    assert first.embedded == first.chunks
    assert second.embedded == 0
    assert len(services.llm.embed_calls) == calls_after_first   # no Gemini call at all


def test_only_changed_chunks_are_embedded_again(services):
    docs = load_folder(KB)
    ingest_documents(docs, qdrant=services.qdrant, embedder=services.llm,
                     settings=services.settings)
    edited = [d.model_copy(update={"text": d.text.replace("Retry-After", "Retry-After (seconds)")})
              if d.doc_id == "rate-limits" else d for d in docs]
    result = ingest_documents(edited, qdrant=services.qdrant, embedder=services.llm,
                              settings=services.settings)
    assert 0 < result.embedded < 5                     # only the edited rate-limits chunks
    assert services.llm.embed_calls[-1][0] == result.embedded


def test_shorter_new_version_removes_stale_chunks(services):
    ingest_kb(services)
    before = count_points(services.qdrant, services.settings)
    short = Document(doc_id="webhooks", category="integrations", title="Webhooks",
                     text="# Webhooks\n\n" + "Webhooks were rewritten. " * 20, source="x")
    ingest_documents([short], qdrant=services.qdrant, embedder=services.llm,
                     settings=services.settings)
    hits, _ = services.qdrant.scroll(services.settings.collection, limit=50, scroll_filter=
                                     models.Filter(must=[models.FieldCondition(
                                         key="doc_id", match=models.MatchValue(value="webhooks"))]))
    assert len(hits) == 1
    assert count_points(services.qdrant, services.settings) < before


def test_category_filter_on_dense_search(services):
    ingest_kb(services)
    query = services.llm.embed(["which plan includes single sign-on"], "RETRIEVAL_QUERY")[0]
    hits = services.qdrant.query_points(
        services.settings.collection, query=query, using="dense", limit=5,
        query_filter=models.Filter(must=[models.FieldCondition(
            key="category", match=models.MatchValue(value="billing"))]),
    ).points
    assert hits and {h.payload["category"] for h in hits} == {"billing"}


def test_duplicate_doc_ids_rejected(services):
    d = Document(doc_id="a", category="c", title="A", text="# A\nbody")
    with pytest.raises(ValueError, match="duplicate"):
        ingest_documents([d, d], qdrant=services.qdrant, embedder=services.llm,
                         settings=services.settings)


def test_path_outside_ingest_root_rejected():
    with pytest.raises(ValueError, match="inside"):
        resolve_ingest_path("..", "data")
    with pytest.raises(ValueError, match="not a folder"):
        resolve_ingest_path("data/missing", "data")
    assert resolve_ingest_path("data/kb", "data") == KB.resolve()


@pytest.fixture
def api(services):
    with TestClient(create_app(services)) as client:
        yield client


def test_api_ingest_by_path(api):
    r = api.post("/ingest", json={"path": "data/kb"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["documents"] == 10 and body["corpus_version"] == 1
    health = api.get("/health").json()
    assert health["points"] == body["chunks"]


def test_api_ingest_documents(api):
    r = api.post("/ingest", json={"documents": [
        {"doc_id": "faq", "category": "guides", "title": "FAQ", "text": "# FAQ\n\nHello."}]})
    assert r.status_code == 200, r.text
    assert r.json()["chunks"] == 1


@pytest.mark.parametrize("payload, status", [
    ({"path": "../"}, 400),                                      # outside INGEST_ROOT
    ({}, 422),                                                   # neither documents nor path
    ({"path": "data/kb", "documents": []}, 422),                 # both
    ({"documents": [{"doc_id": "Bad ID!", "category": "c", "title": "t", "text": "x"}]}, 422),
])
def test_api_ingest_rejects_bad_requests(api, payload, status):
    assert api.post("/ingest", json=payload).status_code == status


def test_reingest_leaves_search_results_exactly_the_same(services):
    """On a Qdrant server, rewriting unchanged chunks used to shift BM25 scores by up to 8%."""
    from app.sparse import encode_query
    from app.store import sparse_search

    def search():
        hits = sparse_search(services.qdrant, services.settings,
                             encode_query("rotate api key quota"), None, 25)
        return [(h.chunk_id, round(h.score, 5)) for h in hits]

    ingest_kb(services)
    before = search()
    ingest_kb(services)
    assert before and search() == before


def test_only_changed_chunks_are_written(services, monkeypatch):
    ingest_kb(services)
    written = []
    real = services.qdrant.upsert

    def upsert(collection, points, **kwargs):
        if collection == services.settings.collection:
            written.extend(p.payload["doc_id"] for p in points)
        return real(collection, points=points, **kwargs)

    monkeypatch.setattr(services.qdrant, "upsert", upsert)
    docs = load_folder(KB)
    docs[0] = docs[0].model_copy(update={"title": "New title"})
    ingest_documents(docs, qdrant=services.qdrant, embedder=services.llm,
                     settings=services.settings)
    assert set(written) == {docs[0].doc_id}
