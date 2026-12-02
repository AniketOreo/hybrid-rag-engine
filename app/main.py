"""FastAPI app. Phase 2 adds POST /ingest; it is hardened (auth, limits) in Phase 8.

Run:  uvicorn app.main:app --reload
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.ingest import ingest_documents, load_folder, resolve_ingest_path
from app.schemas import IngestRequest, IngestResponse
from app.services import Services, build_services
from app.store import count_points, ensure_collections, get_meta

log = logging.getLogger(__name__)


def create_app(services: Services | None = None) -> FastAPI:
    """Tests pass their own Services (fake Gemini, in-memory Qdrant)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned = services is None
        app.state.services = services or build_services()
        ensure_collections(app.state.services.qdrant, app.state.services.settings)
        yield
        if owned:
            app.state.services.qdrant.close()

    app = FastAPI(title="Hybrid RAG Engine", version="0.2.0", lifespan=lifespan)

    def svc(request: Request) -> Services:
        return request.app.state.services

    @app.get("/health")
    def health(request: Request):
        s = svc(request)
        meta = get_meta(s.qdrant, s.settings)
        return {"status": "ok", "points": count_points(s.qdrant, s.settings),
                "corpus_version": meta.get("corpus_version", 0), "avgdl": meta.get("avgdl")}

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(body: IngestRequest, request: Request):
        s = svc(request)
        try:
            if body.path is not None:
                docs = load_folder(resolve_ingest_path(body.path, s.settings.ingest_root))
            else:
                docs = body.documents
            if not docs:
                raise ValueError("no documents to ingest")
            return ingest_documents(docs, qdrant=s.qdrant, embedder=s.llm, settings=s.settings)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except RuntimeError as e:  # e.g. GEMINI_API_KEY missing
            raise HTTPException(status_code=503, detail=str(e))
        except Exception as e:
            log.exception("ingest failed")
            raise HTTPException(status_code=502, detail=f"ingest failed: {type(e).__name__}")

    return app


app = create_app()
