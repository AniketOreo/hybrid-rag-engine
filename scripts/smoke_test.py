"""Phase 0 smoke test: checks that Gemini, FlashRank and Qdrant all work on this machine.

Run from the project root:  python scripts/smoke_test.py
Checks 1-2 need GEMINI_API_KEY in .env; they are skipped if it is missing.
"""
import os
import sys
import traceback

from dotenv import load_dotenv

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
GEN_MODEL = os.getenv("GEN_MODEL", "gemini-3.5-flash-lite")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "ms-marco-MiniLM-L-12-v2")

results: list[tuple[str, str, str]] = []


def check(name):
    def wrap(fn):
        try:
            detail = fn()
            results.append((name, "PASS", detail))
        except SkipCheck as e:
            results.append((name, "SKIP", str(e)))
        except Exception as e:  # noqa: BLE001 - report every failure
            results.append((name, "FAIL", f"{type(e).__name__}: {e}"))
            traceback.print_exc()
        return fn
    return wrap


class SkipCheck(Exception):
    pass


def gemini_client():
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise SkipCheck("GEMINI_API_KEY not set in .env")
    from google import genai
    return genai.Client(api_key=key)


@check("1. Gemini embedding")
def _embedding():
    from google.genai import types
    client = gemini_client()
    resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=["hello world"],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT",
                                        output_dimensionality=EMBED_DIM),
    )
    dims = len(resp.embeddings[0].values)
    assert dims == EMBED_DIM, f"expected {EMBED_DIM} dims, got {dims}"
    return f"{dims} dims from {EMBED_MODEL}"


@check("2. Gemini generation")
def _generation():
    client = gemini_client()
    resp = client.models.generate_content(model=GEN_MODEL,
                                          contents="Reply with the single word OK.")
    text = (resp.text or "").strip()
    assert text, "empty response"
    return f"{GEN_MODEL} replied {text!r}"


@check("3. FlashRank rerank")
def _rerank():
    from flashrank import Ranker, RerankRequest
    ranker = Ranker(model_name=RERANKER_MODEL, cache_dir="models")
    out = ranker.rerank(RerankRequest(query="reset my password", passages=[
        {"id": 2, "text": "How invoices are generated each month"},
        {"id": 1, "text": "Steps to reset your account password"},
    ]))
    assert out[0]["id"] == 1, f"expected passage 1 first, got {out[0]['id']}"
    return f"{RERANKER_MODEL} ranked the password passage first (score {out[0]['score']:.3f})"


@check("4. Qdrant hybrid query (dense + sparse IDF, RRF)")
def _qdrant():
    from qdrant_client import QdrantClient, models
    q = QdrantClient(":memory:")
    q.create_collection(
        "t",
        vectors_config={"dense": models.VectorParams(size=3, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    q.upsert("t", points=[
        models.PointStruct(id=1, payload={"category": "a"}, vector={
            "dense": [1, 0, 0], "bm25": models.SparseVector(indices=[7], values=[1.0])}),
        models.PointStruct(id=2, payload={"category": "b"}, vector={
            "dense": [0, 1, 0], "bm25": models.SparseVector(indices=[9], values=[1.0])}),
    ])
    res = q.query_points(
        "t",
        prefetch=[
            models.Prefetch(query=[1, 0, 0], using="dense", limit=5),
            models.Prefetch(query=models.SparseVector(indices=[9], values=[1.0]),
                            using="bm25", limit=5),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=5,
    )
    ids = sorted(p.id for p in res.points)
    assert ids == [1, 2], f"expected both points, got {ids}"

    flt = models.Filter(must=[models.FieldCondition(key="category",
                                                    match=models.MatchValue(value="b"))])
    res_f = q.query_points(
        "t",
        prefetch=[
            models.Prefetch(query=[1, 0, 0], using="dense", limit=5, filter=flt),
            models.Prefetch(query=models.SparseVector(indices=[9], values=[1.0]),
                            using="bm25", limit=5, filter=flt),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=5,
    )
    ids_f = [p.id for p in res_f.points]
    assert ids_f == [2], f"filter should leave only point 2, got {ids_f}"
    return "RRF fusion returned both points; category filter returned only point 2"


if __name__ == "__main__":
    print()
    for name, status, detail in results:
        print(f"[{status}] {name}: {detail}")
    failed = [r for r in results if r[1] == "FAIL"]
    skipped = [r for r in results if r[1] == "SKIP"]
    print()
    if failed:
        print(f"{len(failed)} check(s) failed.")
        sys.exit(1)
    if skipped:
        print("No failures, but some checks were skipped. Add GEMINI_API_KEY to .env and rerun.")
    else:
        print("All checks passed.")
