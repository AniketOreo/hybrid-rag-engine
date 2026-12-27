"""Temporary workspaces: a visitor's own documents, searchable for an hour, kept apart from the
main library.

Each workspace gets its own three Qdrant collections (chunks, index_meta, semantic cache), so the
same ingest, search, cache and answer code runs unchanged on it. One workspace can't see another's
documents, and none of them changes the word statistics BM25 uses for the main library.

Qdrant is the only record: a workspace exists while its collections do, and its index_meta point
holds when it expires. Expired workspaces are deleted whenever a new one is made or an old one is
opened, so nothing needs to run in the background.
"""
from __future__ import annotations

import logging
import re
import secrets
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Callable

from app.chunking import chunk_document
from app.config import Settings
from app.errors import BadRequest, Busy, NotFound
from app.frontmatter import parse_front_matter
from app.ingest import ingest_documents
from app.ratelimit import DailyLimit
from app.schemas import (WORKSPACE_PATTERN, Document, UploadedFile, WorkspaceDocument,
                         WorkspaceInfo)
from app.services import Services
from app.store import ensure_collections, get_meta, set_meta

log = logging.getLogger(__name__)

SUFFIXES = (".md", ".markdown", ".txt")
WORKSPACE_ID = re.compile(WORKSPACE_PATTERN)
TITLE = re.compile(r"^#\s+(.+?)\s*#*\s*$", re.MULTILINE)


def settings_for(s: Settings, workspace_id: str) -> Settings:
    """The main settings with the workspace's own collection names."""
    prefix = f"{s.collection}__ws_{workspace_id}_"
    return s.model_copy(update={"collection": prefix + "chunks", "meta_collection": prefix + "meta",
                                "cache_collection": prefix + "cache"})


def slug(name: str) -> str:
    """'Refund Policy (v2).md' -> 'refund-policy-v2', a valid doc_id."""
    stem = name
    for suffix in SUFFIXES:
        if stem.lower().endswith(suffix):
            stem = stem[:-len(suffix)]
    return re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:60].strip("-")


def guess_title(body: str) -> str | None:
    """The first '# ' heading, else a short first line such as 'Shipping' in plain text."""
    if heading := TITLE.search(body):
        return heading.group(1)
    first = body.strip().splitlines()[0].strip().lstrip("#").strip()
    return first if 0 < len(first) <= 80 and not first.endswith((".", ":", ",")) else None


def to_documents(files: list[UploadedFile], max_files: int, max_bytes: int) -> list[Document]:
    """Turn uploaded Markdown or text files into Documents.

    Front matter is optional here: the title comes from it, else from the first '# ' heading or
    a short first line, else from the file name.
    """
    if len(files) > max_files:
        raise BadRequest(f"at most {max_files} files at a time")
    size = sum(len(f.text.encode("utf-8")) for f in files)
    if size > max_bytes:
        raise BadRequest(f"the files add up to {size // 1000} KB; the limit is {max_bytes // 1000} KB")
    docs, used = [], set()
    for n, f in enumerate(files, start=1):
        name = PurePosixPath(f.name.replace("\\", "/")).name      # never a folder path
        if not name.lower().endswith(SUFFIXES):
            raise BadRequest(f"{name}: only Markdown (.md) and text (.txt) files can be used")
        meta, body = parse_front_matter(f.text)
        meta = meta or {}
        if not body.strip():
            raise BadRequest(f"{name} is empty")
        doc_id = base = slug(name) or f"document-{n}"
        k = 2
        while doc_id in used:
            doc_id, k = f"{base}-{k}", k + 1
        used.add(doc_id)
        title = meta.get("title") or guess_title(body) or PurePosixPath(name).stem
        docs.append(Document(doc_id=doc_id, title=title[:200], text=body,
                             category=(meta.get("category") or "uploaded")[:64],
                             source=f"upload:{name}"[:300]))
    return docs


class Workspaces:
    def __init__(self, services: Services, clock: Callable[[], float] = time.time):
        self.services = services
        self.s = services.settings
        self.clock = clock
        self.lock = threading.Lock()
        self.daily = DailyLimit(self.s.workspaces_per_day,
                                message="today's workspaces are used up, please try again tomorrow")

    @property
    def enabled(self) -> bool:
        return self.s.workspaces_enabled

    def limits(self) -> dict | None:
        """What the website shows next to the upload form; None when workspaces are off."""
        if not self.enabled:
            return None
        return {"max_files": self.s.workspace_max_files, "max_bytes": self.s.workspace_max_bytes,
                "ttl_minutes": self.s.workspace_ttl_minutes, "suffixes": list(SUFFIXES)}

    def _check_enabled(self) -> None:
        if not self.enabled:
            raise NotFound("trying your own documents is switched off on this server")

    def ids(self) -> list[str]:
        prefix = f"{self.s.collection}__ws_"
        names = [c.name for c in self.services.qdrant.get_collections().collections]
        return [n[len(prefix):-len("_meta")] for n in names
                if n.startswith(prefix) and n.endswith("_meta")]

    def drop(self, workspace_id: str) -> None:
        ws = settings_for(self.s, workspace_id)
        for name in (ws.collection, ws.meta_collection, ws.cache_collection):
            if self.services.qdrant.collection_exists(name):
                self.services.qdrant.delete_collection(name)

    def _expired(self, meta: dict) -> bool:
        return not meta.get("expires_at") or meta["expires_at"] <= self.clock()

    def sweep(self) -> None:
        for workspace_id in self.ids():
            if self._expired(get_meta(self.services.qdrant, settings_for(self.s, workspace_id))):
                self.drop(workspace_id)
                log.info("deleted expired workspace %s", workspace_id)

    def info(self, workspace_id: str) -> WorkspaceInfo:
        self._check_enabled()
        gone = NotFound("this workspace has expired or doesn't exist; please upload the documents again")
        if not WORKSPACE_ID.match(workspace_id):
            raise gone
        meta = get_meta(self.services.qdrant, settings_for(self.s, workspace_id))
        if self._expired(meta):
            if meta:
                self.drop(workspace_id)
            raise gone
        docs = [WorkspaceDocument(**d) for d in meta.get("documents", [])]
        return WorkspaceInfo(workspace_id=workspace_id, documents=docs,
                             chunks=sum(d.chunks for d in docs),
                             expires_at=datetime.fromtimestamp(meta["expires_at"], UTC).isoformat())

    def services_for(self, workspace_id: str | None) -> Services:
        """The services to answer with: the main library, or one workspace's own collections."""
        if workspace_id is None:
            return self.services
        self.info(workspace_id)
        return replace(self.services, settings=settings_for(self.s, workspace_id))

    def create(self, files: list[UploadedFile]) -> WorkspaceInfo:
        self._check_enabled()
        s = self.s
        docs = to_documents(files, s.workspace_max_files, s.workspace_max_bytes)
        chunks = {d.doc_id: chunk_document(d, s.chunk_max_tokens, s.chunk_min_tokens) for d in docs}
        total = sum(len(c) for c in chunks.values())
        if total > s.workspace_max_chunks:
            raise BadRequest(f"these files make {total} sections; the limit is {s.workspace_max_chunks}")
        if not total:
            raise BadRequest("the files have no text to search")

        with self.lock:          # count and reserve together, so two uploads can't both take the last place
            self.sweep()
            if len(self.ids()) >= s.workspace_max_active:
                raise Busy("too many people are trying their own documents right now; "
                           "please try again in a few minutes", retry_after=300)
            self.daily.take()
            workspace_id = secrets.token_hex(8)
            ws = settings_for(s, workspace_id)
            ensure_collections(self.services.qdrant, ws)
            expires = self.clock() + s.workspace_ttl_minutes * 60
            set_meta(self.services.qdrant, ws, expires_at=expires, documents=[
                WorkspaceDocument(doc_id=d.doc_id, title=d.title, source=d.source,
                                  chunks=len(chunks[d.doc_id])).model_dump() for d in docs])
        try:                     # embedding takes seconds: other workspaces needn't wait for it
            ingest_documents(docs, qdrant=self.services.qdrant, embedder=self.services.llm,
                             settings=ws)
        except Exception:
            self.drop(workspace_id)
            raise
        log.info("created workspace %s: %d documents, %d chunks", workspace_id, len(docs), total)
        return self.info(workspace_id)
