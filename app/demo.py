"""What the demo website needs besides the API itself: the page, saved example answers, the
evaluation report, live numbers and a 3D map of the library."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from app.config import Settings
from app.errors import NotFound
from app.schemas import BREADCRUMB_SEP, QueryRequest, QueryResponse
from app.store import get_meta

STATIC = Path(__file__).parent / "static"
REPORT = Path("reports/latest.json")
EXAMPLES = Path("demo/examples.json")
MAP_LIMIT = 500     # chunks on the map; the calculation grows quickly beyond this
PAGE_HEADERS = {"Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
                                           "base-uri 'none'; form-action 'self'"}
router = APIRouter()


@lru_cache
def load_examples() -> list[dict]:
    """[{"question", "saved_at", "response"}], written by scripts/build_examples.py"""
    return json.loads(EXAMPLES.read_text(encoding="utf-8")) if EXAMPLES.exists() else []


def saved_answer(body: QueryRequest) -> QueryResponse | None:
    """The stored answer to an example question, for when Gemini can't answer."""
    wanted = " ".join(body.question.lower().split())
    for e in load_examples():
        if e["question"].lower() == wanted and not body.filters:
            return QueryResponse(**e["response"], saved_at=e["saved_at"])
    return None


@router.get("/", include_in_schema=False)
def page():
    return FileResponse(STATIC / "index.html", headers=PAGE_HEADERS)


@router.get("/examples")
def examples() -> list[str]:
    """Questions that always have an answer, even when Gemini is unavailable."""
    return [e["question"] for e in load_examples()]


@router.get("/examples/{index}", response_model=QueryResponse)
def example(index: int):
    """The saved answer to one example question, with everything the pipeline found."""
    if not 0 <= index < len(load_examples()):
        raise NotFound("no such example")
    e = load_examples()[index]
    return QueryResponse(**e["response"], saved_at=e["saved_at"])


@router.get("/eval/latest")
def evaluation():
    """The latest evaluation report, exactly as eval/run_eval.py wrote it."""
    if not REPORT.exists():
        raise NotFound("no evaluation report yet")
    return FileResponse(REPORT, media_type="application/json")


@router.get("/stats")
def stats(request: Request):
    """Counts and timings since the server started."""
    return request.app.state.stats.snapshot()


@router.get("/map")
def library_map(request: Request, workspace: str | None = None) -> list[dict]:
    """Every chunk as a point in 3D. Chunks with similar meaning end up close together.
    With ?workspace=..., the chunks of that temporary workspace instead."""
    state = request.app.state
    if workspace is not None:       # small, and gone within the hour: not worth keeping
        s = state.workspaces.services_for(workspace)
        return build_map(s.qdrant, s.settings)
    s = state.services
    version = get_meta(s.qdrant, s.settings).get("corpus_version")
    if state.map[0] != version:
        state.map = (version, build_map(s.qdrant, s.settings))
    return state.map[1]


def build_map(qdrant, s: Settings) -> list[dict]:
    """PCA keeps the 3 directions in which the 768-number embeddings differ most."""
    points, _ = qdrant.scroll(s.collection, limit=MAP_LIMIT, with_vectors=["dense"],
                              with_payload=["doc_id", "title", "heading_path"])
    if not points:
        return []
    x = np.array([p.vector["dense"] for p in points])
    x -= x.mean(axis=0)
    u, size, _ = np.linalg.svd(x, full_matrices=False)
    xyz = np.zeros((len(points), 3))
    xyz[:, :min(3, len(size))] = (u * size)[:, :3]
    xyz /= np.abs(xyz).max() or 1
    return [{"chunk_id": str(p.id), "doc_id": p.payload["doc_id"], "title": p.payload["title"],
             "section": BREADCRUMB_SEP.join(p.payload["heading_path"]) or p.payload["title"],
             "xyz": [round(float(v), 3) for v in row]} for p, row in zip(points, xyz)]
