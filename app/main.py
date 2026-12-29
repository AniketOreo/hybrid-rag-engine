"""FastAPI app: /query, /search, /ingest, /workspaces, /health, and the demo website
(app/demo.py) at /.
Interactive docs at /docs.

Run:  uvicorn app.main:app --reload

Endpoints are plain `def`, so FastAPI runs them in worker threads: slow Gemini calls and
CPU-bound reranking never block the event loop.
"""
from __future__ import annotations

import hmac
import json
import logging
import math
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import Depends, FastAPI, Request, Response, Security
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from qdrant_client.http.exceptions import ApiException

from app import demo
from app.errors import (AppError, BadRequest, Conflict, DailyLimitReached, Forbidden, NotConfigured,
                        NotFound, RateLimited, UpstreamError)
from app.ingest import ingest_documents, load_folder, resolve_ingest_path
from app.pipeline import answer
from app.ratelimit import RateLimiter
from app.retrieval import elapsed_ms, retrieve
from app.schemas import (IngestRequest, IngestResponse, QueryRequest, QueryResponse,
                         RetrievalResult, SearchRequest, WorkspaceInfo, WorkspaceRequest)
from app.services import Services, build_services
from app.snapshot import load_index
from app.stats import Stats
from app.store import count_points, ensure_collections, get_meta
from app.workspaces import Workspaces

log = logging.getLogger(__name__)
admin_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)


def setup_logging() -> None:
    """uvicorn only configures its own loggers; without this, the app's INFO lines vanish."""
    logger = logging.getLogger("app")
    logger.setLevel(logging.INFO)
    logger.propagate = False    # FlashRank also configures the root logger: no double lines
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)


def svc(request: Request) -> Services:
    return request.app.state.services


def require_admin(request: Request, key: str | None = Security(admin_key_header)) -> None:
    """Open when no ADMIN_KEY is set (local development), except in a public demo."""
    s = svc(request).settings
    if not s.admin_key and not s.public_demo:
        return
    if not s.admin_key or not hmac.compare_digest((key or "").encode(), s.admin_key.encode()):
        raise Forbidden("a valid X-Admin-Key header is required")


def client_ip(request: Request) -> str:
    """The client IP comes from the connection. Behind a proxy that is the proxy's own address,
    so CLIENT_IP_HEADER names a header the proxy always overwrites. X-Forwarded-For is not one:
    anyone can send it."""
    header = svc(request).settings.client_ip_header
    return (header and request.headers.get(header)) or (request.client.host if request.client else "?")


def limit_rate(request: Request) -> None:
    wait = request.app.state.limiter.wait_time(client_ip(request))
    if wait > 0:
        raise RateLimited("too many requests, please slow down", retry_after=wait)


def limit_uploads(request: Request) -> None:
    """Making a workspace embeds every section, so it has its own, lower limit."""
    wait = request.app.state.upload_limiter.wait_time(client_ip(request))
    if wait > 0:
        raise RateLimited("too many uploads, please wait a minute", retry_after=wait)


def workspaces(request: Request) -> Workspaces:
    return request.app.state.workspaces


async def read_body(request: Request, limit: int) -> bytes:
    """The body, refused as soon as it passes `limit` bytes, before it is all in memory."""
    body = bytearray()
    async for part in request.stream():
        body += part
        if len(body) > limit:
            raise BadRequest(f"the upload is too large; the limit is {limit // 1000} KB")
    return bytes(body)


def error_response(request: Request, status: int, message: str,
                   retry_after: float | None = None) -> JSONResponse:
    headers = {"Retry-After": str(math.ceil(retry_after))} if retry_after else None
    return JSONResponse({"detail": message, "request_id": request.state.request_id},
                        status_code=status, headers=headers)


def create_app(services: Services | None = None) -> FastAPI:
    """Tests pass their own Services (fake Gemini, in-memory Qdrant)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned = services is None
        if owned:
            setup_logging()
        s = services or build_services()     # clients and the reranker model load once, here
        app.state.services = s
        app.state.limiter = RateLimiter(s.settings.rate_limit_per_minute)
        app.state.upload_limiter = RateLimiter(s.settings.workspace_uploads_per_minute)
        app.state.workspaces = Workspaces(s)
        app.state.ingest_lock = threading.Lock()
        app.state.stats = Stats()
        app.state.map = (None, [])
        ensure_collections(s.qdrant, s.settings)
        if s.settings.load_index:
            n = load_index(s.qdrant, s.settings, Path(s.settings.load_index))
            log.info("loaded %d chunks from %s", n, s.settings.load_index)
        yield
        if owned:
            s.qdrant.close()

    app = FastAPI(title="Hybrid RAG Engine", version="1.0.0", lifespan=lifespan)
    app.add_middleware(GZipMiddleware)
    app.include_router(demo.router)
    app.mount("/static", StaticFiles(directory=demo.STATIC), name="static")

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        """One JSON log line per request. An unexpected error becomes a 500 that shows only
        the request id; the details stay in the log under the same id."""
        started = perf_counter()
        request.state.request_id = request_id = uuid.uuid4().hex[:12]
        request.state.log = {}
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unexpected error, request_id=%s", request_id)
            response = error_response(request, 500, "internal error")
        response.headers["X-Request-ID"] = request_id
        if request.url.path == "/query":
            app.state.stats.record(response.status_code, request.state.log)
        log.info(json.dumps({"request_id": request_id, "method": request.method,
                             "path": request.url.path, "status": response.status_code,
                             "ms": elapsed_ms(started), **request.state.log}))
        return response

    @app.exception_handler(AppError)
    def app_error(request: Request, e: AppError):
        request.state.log["error"] = f"{type(e).__name__}: {e}"
        return error_response(request, e.status, str(e), e.retry_after)

    @app.exception_handler(ApiException)
    def qdrant_error(request: Request, e: ApiException):
        log.error("Qdrant call failed, request_id=%s: %s", request.state.request_id, e)
        return error_response(request, 503, "the search index is unavailable", retry_after=10)

    @app.get("/health")
    def health(request: Request):
        s = svc(request)
        meta = get_meta(s.qdrant, s.settings)
        return {"status": "ok", "points": count_points(s.qdrant, s.settings),
                "corpus_version": meta.get("corpus_version", 0), "avgdl": meta.get("avgdl"),
                "embed_model": s.settings.embed_model, "gen_model": s.settings.gen_model,
                "reranker": s.reranker.model_name if s.reranker else None,
                "workspaces": workspaces(request).limits()}

    @app.post("/query", response_model=QueryResponse, dependencies=[Depends(limit_rate)])
    def query(body: QueryRequest, request: Request):
        """Answer a question from the ingested documents, with citations."""
        services = workspaces(request).services_for(body.workspace)
        try:
            r = answer(body.question, body.mode, body.filters, services=services,
                       debug=body.debug, use_cache=body.use_cache,
                       check_conflicts=body.check_conflicts)
        except (UpstreamError, NotConfigured, DailyLimitReached) as e:
            saved = svc(request).settings.public_demo and body.workspace is None
            r = demo.saved_answer(body) if saved else None
            if r is None:
                raise
            request.state.log.update(saved=True, error=f"{type(e).__name__}: {e}")
            return r
        request.state.log.update(mode=r.mode, cache_hit=r.cache_hit, answerable=r.answerable,
                                 citations=len(r.citations), conflicts=len(r.conflicts),
                                 latency_ms=r.latency_ms)
        return r

    @app.post("/search", response_model=RetrievalResult, dependencies=[Depends(limit_rate)])
    def search(body: SearchRequest, request: Request):
        """Retrieval only, no answer generation: shows which chunks each mode finds."""
        r = retrieve(body.question, body.mode, body.filters, debug=body.debug,
                     services=workspaces(request).services_for(body.workspace))
        request.state.log.update(mode=r.mode, latency_ms=r.timings)
        return r

    @app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_admin)])
    def ingest(body: IngestRequest, request: Request):
        """Load or replace documents. Needs X-Admin-Key when ADMIN_KEY is set."""
        s = svc(request)
        if body.path is not None:
            docs = load_folder(resolve_ingest_path(body.path, s.settings.ingest_root))
        else:
            docs = body.documents
        if not docs:
            raise BadRequest("no documents to ingest")
        lock = request.app.state.ingest_lock
        if not lock.acquire(blocking=False):
            raise Conflict("another ingest is already running")
        try:
            return ingest_documents(docs, qdrant=s.qdrant, embedder=s.llm, settings=s.settings)
        finally:
            lock.release()

    @app.post("/workspaces", response_model=WorkspaceInfo, status_code=201,
              dependencies=[Depends(limit_rate)])
    async def create_workspace(request: Request):
        """Upload a few Markdown or text files into a temporary workspace of your own.

        Body: {"files": [{"name": "refunds.md", "text": "# Refunds ..."}]}. Then send the
        returned workspace_id with /query or /search. The workspace is deleted when it expires.
        """
        spaces = workspaces(request)
        if not spaces.enabled:
            raise NotFound("trying your own documents is switched off on this server")
        limit_uploads(request)
        raw = await read_body(request, 2 * spaces.s.workspace_max_bytes + 16_000)  # JSON escapes
        try:
            body = WorkspaceRequest.model_validate_json(raw)
        except ValidationError as e:
            problem = e.errors()[0]
            where = ".".join(str(p) for p in problem["loc"]) or "body"
            raise BadRequest(f"{where}: {problem['msg']}") from None
        info = await run_in_threadpool(spaces.create, body.files)
        request.state.log.update(workspace=info.workspace_id, chunks=info.chunks)
        return info

    @app.get("/workspaces/{workspace_id}", response_model=WorkspaceInfo)
    def workspace(workspace_id: str, request: Request):
        """Which documents a workspace holds and when it will be deleted."""
        return workspaces(request).info(workspace_id)

    @app.delete("/workspaces/{workspace_id}", status_code=204)
    def delete_workspace(workspace_id: str, request: Request):
        """Delete a workspace now instead of waiting for it to expire."""
        workspaces(request).info(workspace_id)
        workspaces(request).drop(workspace_id)
        return Response(status_code=204)

    return app


app = create_app()
