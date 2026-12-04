"""Qdrant: client factory, collection setup, and the writes the ingest pipeline needs."""
from __future__ import annotations

import threading

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.rrf import qdrant_rrf_k
from app.schemas import Chunk, Hit

META_POINT_ID = 1
UPSERT_BATCH = 64
HIT_FIELDS = ["doc_id", "source", "category", "title", "heading_path", "text"]


class LockedClient:
    """Embedded Qdrant is not thread-safe: a search during a write fails with IndexError or
    sqlite errors. This runs its calls one at a time (a few ms each). A Qdrant server handles
    concurrency itself and doesn't need it."""

    def __init__(self, client: QdrantClient):
        self._client = client
        self._lock = threading.RLock()

    def __getattr__(self, name: str):
        attr = getattr(self._client, name)
        if not callable(attr):
            return attr

        def locked(*args, **kwargs):
            with self._lock:
                return attr(*args, **kwargs)
        return locked


def make_client(s: Settings) -> QdrantClient | LockedClient:
    if s.qdrant_mode == "memory":
        return LockedClient(QdrantClient(":memory:"))
    if s.qdrant_mode == "local":
        return LockedClient(QdrantClient(path=s.qdrant_path))
    return QdrantClient(url=s.qdrant_url)


def ensure_collections(client: QdrantClient, s: Settings) -> None:
    """Create the chunk, index_meta (one point) and semantic cache collections if missing."""
    if not client.collection_exists(s.collection):
        client.create_collection(
            s.collection,
            vectors_config={"dense": models.VectorParams(
                size=s.embed_dim, distance=models.Distance.COSINE)},
            # BM25: we store term frequencies, Qdrant applies IDF at query time (Phase 3)
            sparse_vectors_config={"bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF)},
        )
        if s.qdrant_mode == "server":  # embedded Qdrant ignores payload indexes
            for field in ("doc_id", "category", "source"):
                client.create_payload_index(s.collection, field_name=field,
                                            field_schema=models.PayloadSchemaType.KEYWORD)
    if not client.collection_exists(s.meta_collection):
        client.create_collection(
            s.meta_collection,
            vectors_config=models.VectorParams(size=1, distance=models.Distance.DOT),
        )
    _create_cache(client, s)


def _create_cache(client: QdrantClient, s: Settings) -> None:
    if client.collection_exists(s.cache_collection):
        return
    client.create_collection(s.cache_collection, vectors_config=models.VectorParams(
        size=s.embed_dim, distance=models.Distance.COSINE))
    if s.qdrant_mode == "server":
        client.create_payload_index(s.cache_collection, field_name="key",
                                    field_schema=models.PayloadSchemaType.KEYWORD)


def delete_stale(client: QdrantClient, s: Settings, doc_ids: list[str], keep: list[str]) -> None:
    """Remove the documents' chunks that are not in `keep` (a new version has fewer chunks)."""
    client.delete(s.collection, wait=True, points_selector=models.FilterSelector(
        filter=models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))],
            must_not=[models.HasIdCondition(has_id=keep)])))


def _vectors(dense: list[float], sparse: models.SparseVector) -> dict:
    vec: dict = {"dense": dense}
    if sparse.indices:          # a chunk with no keywords simply has no bm25 vector
        vec["bm25"] = sparse
    return vec


def upsert_chunks(client: QdrantClient, s: Settings, chunks: list[Chunk],
                  dense: list[list[float]], sparse: list[models.SparseVector]) -> None:
    if not len(chunks) == len(dense) == len(sparse):
        raise ValueError(f"{len(chunks)} chunks, {len(dense)} dense, {len(sparse)} sparse")
    points = [
        models.PointStruct(id=c.chunk_id, vector=_vectors(d, sp), payload=c.model_dump())
        for c, d, sp in zip(chunks, dense, sparse)
    ]
    for start in range(0, len(points), UPSERT_BATCH):
        client.upsert(s.collection, points=points[start:start + UPSERT_BATCH], wait=True)


def scroll_payloads(client: QdrantClient, s: Settings, fields: list[str] | bool = True):
    """Yield (point_id, payload) for every point in the chunk collection."""
    offset = None
    while True:
        points, offset = client.scroll(s.collection, limit=256, offset=offset,
                                       with_payload=fields, with_vectors=False)
        for p in points:
            yield str(p.id), p.payload or {}
        if offset is None:
            return


def update_sparse(client: QdrantClient, s: Settings,
                  items: list[tuple[str, models.SparseVector]]) -> None:
    """Replace only the bm25 vector of existing points (the dense vector is untouched)."""
    batch = [models.PointVectors(id=pid, vector={"bm25": sp}) for pid, sp in items if sp.indices]
    for start in range(0, len(batch), UPSERT_BATCH):
        client.update_vectors(s.collection, points=batch[start:start + UPSERT_BATCH], wait=True)


def count_points(client: QdrantClient, s: Settings) -> int:
    if not client.collection_exists(s.collection):
        return 0
    return client.count(s.collection, exact=True).count


def get_meta(client: QdrantClient, s: Settings) -> dict:
    if not client.collection_exists(s.meta_collection):
        return {}
    found = client.retrieve(s.meta_collection, ids=[META_POINT_ID], with_payload=True)
    return dict(found[0].payload or {}) if found else {}


def set_meta(client: QdrantClient, s: Settings, **values) -> dict:
    meta = {**get_meta(client, s), **values}
    client.upsert(s.meta_collection, wait=True, points=[
        models.PointStruct(id=META_POINT_ID, vector=[1.0], payload=meta)])
    return meta


def bump_corpus_version(client: QdrantClient, s: Settings) -> int:
    """Every ingest changes the corpus; the semantic cache uses this to drop stale answers."""
    version = int(get_meta(client, s).get("corpus_version", 0)) + 1
    set_meta(client, s, corpus_version=version)
    return version


# ---------------------------------------------------------------- search

def hits_from_points(points) -> list[Hit]:
    # Equal scores are common in RRF, and a Qdrant server may return them in any order
    points = sorted(points, key=lambda p: (-p.score, str(p.id)))
    return [Hit(**{k: (p.payload or {}).get(k) for k in HIT_FIELDS}, chunk_id=str(p.id),
                score=float(p.score), rank=i)
            for i, p in enumerate(points, start=1)]


def dense_search(client: QdrantClient, s: Settings, vector: list[float],
                 flt: models.Filter | None, limit: int) -> list[Hit]:
    res = client.query_points(s.collection, query=vector, using="dense", query_filter=flt,
                              limit=limit, with_payload=HIT_FIELDS)
    return hits_from_points(res.points)


def sparse_search(client: QdrantClient, s: Settings, sparse: models.SparseVector,
                  flt: models.Filter | None, limit: int) -> list[Hit]:
    if not sparse.indices:
        return []
    res = client.query_points(s.collection, query=sparse, using="bm25", query_filter=flt,
                              limit=limit, with_payload=HIT_FIELDS)
    return hits_from_points(res.points)


def hybrid_search(client: QdrantClient, s: Settings, vector: list[float],
                  sparse: models.SparseVector, flt: models.Filter | None, limit: int,
                  prefetch_limit: int | None = None) -> list[Hit]:
    """Dense and BM25 searches fused by Qdrant with RRF.

    The filter goes on each prefetch: on the outer query alone, unfiltered chunks would
    fill the candidate slots first and filtered searches would come back short.
    """
    prefetch_limit = prefetch_limit or limit
    res = client.query_points(
        s.collection,
        prefetch=[
            models.Prefetch(query=vector, using="dense", limit=prefetch_limit, filter=flt),
            models.Prefetch(query=sparse, using="bm25", limit=prefetch_limit, filter=flt),
        ],
        query=models.RrfQuery(rrf=models.Rrf(k=qdrant_rrf_k(s.rrf_k))),
        limit=limit,
        with_payload=HIT_FIELDS,
    )
    return hits_from_points(res.points)
