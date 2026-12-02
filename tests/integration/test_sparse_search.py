"""Phase 3: BM25 vectors in Qdrant, avgdl bookkeeping, and sparse-only search."""
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models

from app.ingest import ingest_documents, load_folder
from app.schemas import Chunk, Document
from app.sparse import encode_document, encode_query
from app.store import get_meta, scroll_payloads

KB = Path("data/kb")


def ingest(services, docs):
    return ingest_documents(docs, qdrant=services.qdrant, embedder=services.llm,
                            settings=services.settings)


def sparse_search(services, text, limit=5):
    return services.qdrant.query_points(services.settings.collection, query=encode_query(text),
                                        using="bm25", limit=limit, with_payload=True).points


def test_every_point_has_bm25_vector_and_avgdl_is_stored(services):
    ingest(services, load_folder(KB))
    points, _ = services.qdrant.scroll(services.settings.collection, limit=500,
                                       with_payload=True, with_vectors=True)
    assert all("bm25" in p.vector and p.payload["bm25_len"] > 0 for p in points)
    avgdl = get_meta(services.qdrant, services.settings)["avgdl"]
    assert avgdl == pytest.approx(sum(p.payload["bm25_len"] for p in points) / len(points))


@pytest.mark.parametrize("identifier", [
    "ERR_REGION_LOCKED", "ERR_CONCURRENCY_429", "max_inflight_requests",
    "rotation_grace_hours", "X-Orbitly-Hmac", "Idempotent-Replayed",
])
def test_chunks_containing_exact_identifier_rank_first(services, identifier):
    ingest(services, load_folder(KB))
    containing = {pid for pid, p in scroll_payloads(services.qdrant, services.settings)
                  if identifier.lower() in Chunk.model_validate(p).embed_text.lower()}
    assert containing
    hits = sparse_search(services, identifier, limit=len(containing) + 3)
    assert {str(h.id) for h in hits[:len(containing)]} == containing


def test_qdrant_applies_idf():
    """A rare word must outweigh a word that appears in most chunks (Modifier.IDF works)."""
    q = QdrantClient(":memory:")
    q.create_collection("t", vectors_config={}, sparse_vectors_config={
        "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    texts = ["rare filler", "common common", "common filler", "common other", "common more"]
    q.upsert("t", points=[models.PointStruct(id=i, vector={"bm25": encode_document(t, 2.0)})
                          for i, t in enumerate(texts)])
    hits = q.query_points("t", query=encode_query("rare common"), using="bm25", limit=5).points
    assert hits[0].id == 0          # without IDF, "common common" (id 1) would win
    q.close()


def test_small_partial_ingest_keeps_stored_avgdl(services):
    docs = load_folder(KB)
    ingest(services, docs)
    before = get_meta(services.qdrant, services.settings)["avgdl"]
    ingest(services, [d for d in docs if d.doc_id == "errors"])
    assert get_meta(services.qdrant, services.settings)["avgdl"] == before


def test_large_drift_reencodes_every_chunk(services):
    ingest(services, load_folder(KB))
    before = get_meta(services.qdrant, services.settings)["avgdl"]
    tiny = "# Notes\n\n" + "\n\n".join(f"## Note {i}\n\n" + "short note text here. " * 10
                                       for i in range(60))
    ingest(services, [Document(doc_id="notes", category="guides", title="Notes", text=tiny)])
    avgdl = get_meta(services.qdrant, services.settings)["avgdl"]
    assert abs(avgdl - before) / before > 0.10

    # an old chunk's stored bm25 vector now matches a fresh encoding with the new avgdl
    pid, payload = next((pid, p) for pid, p in scroll_payloads(services.qdrant, services.settings)
                        if p["doc_id"] == "rate-limits")
    stored = services.qdrant.retrieve(services.settings.collection, ids=[pid],
                                      with_vectors=["bm25"])[0].vector["bm25"]
    expected = encode_document(Chunk.model_validate(payload).embed_text, avgdl)
    assert stored.indices == expected.indices
    assert stored.values == pytest.approx(expected.values, rel=1e-5)
