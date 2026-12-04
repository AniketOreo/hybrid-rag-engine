"""Ingest pipeline: Markdown -> chunks -> Gemini embeddings -> Qdrant.

CLI:  python -m app.ingest data/kb
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path

from qdrant_client import QdrantClient

from app import cache
from app.chunking import chunk_document
from app.config import Settings, get_settings
from app.errors import BadRequest
from app.frontmatter import parse_front_matter
from app.llm import Embedder
from app.schemas import Chunk, Document, IngestResponse
from app.sparse import doc_length, encode_document
from app.store import (bump_corpus_version, delete_stale, ensure_collections, get_meta,
                       scroll_payloads, set_meta, update_sparse, upsert_chunks)

log = logging.getLogger(__name__)

# Re-encode every chunk's BM25 vector when the average chunk length moves more than this
AVGDL_DRIFT = 0.10


def parse_markdown(text: str, source: str) -> Document:
    meta, body = parse_front_matter(text)
    if meta is None:
        raise BadRequest(f"{source}: missing front matter (doc_id, category, title)")
    missing = [k for k in ("doc_id", "category", "title") if not meta.get(k)]
    if missing:
        raise BadRequest(f"{source}: front matter missing {', '.join(missing)}")
    return Document(doc_id=meta["doc_id"], category=meta["category"], title=meta["title"],
                    text=body, source=source)


def _display_path(path: Path) -> str:
    """A project-relative path for citations; never leak absolute server paths."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def load_folder(folder: Path) -> list[Document]:
    files = sorted(folder.glob("*.md"))
    if not files:
        raise BadRequest(f"no .md files in {_display_path(folder)}")
    return [parse_markdown(p.read_text(encoding="utf-8"), _display_path(p)) for p in files]


def resolve_ingest_path(raw: str, root: str) -> Path:
    """Only allow folders inside the configured ingest root (no '../../etc')."""
    root_path = Path(root).resolve()
    folder = Path(raw).resolve()
    if not folder.is_relative_to(root_path):
        raise BadRequest(f"path must be inside '{root}'")
    if not folder.is_dir():
        raise BadRequest(f"'{raw}' is not a folder")
    return folder


def ingest_documents(docs: list[Document], *, qdrant: QdrantClient, embedder: Embedder,
                     settings: Settings) -> IngestResponse:
    ids = [d.doc_id for d in docs]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise BadRequest(f"duplicate doc_id(s): {', '.join(dupes)}")

    ensure_collections(qdrant, settings)
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, settings.chunk_max_tokens, settings.chunk_min_tokens))
    for c in chunks:
        c.embed_hash = embed_hash(c, settings)
        c.bm25_len = doc_length(c.embed_text)

    # Embed before writing anything, so a failed Gemini call leaves the old index intact.
    # Chunks whose text, model and dimension are unchanged reuse their stored vector.
    stored = stored_points(qdrant, settings, chunks)
    known = reusable_vectors(stored, chunks)
    todo = [c for c in chunks if c.chunk_id not in known]
    fresh = embedder.embed([c.embed_text for c in todo], "RETRIEVAL_DOCUMENT") if todo else []
    known.update({c.chunk_id: v for c, v in zip(todo, fresh)})

    # Write only what changed. Rewriting identical chunks would shift BM25 scores on a Qdrant
    # server, which counts the replaced copies in its word statistics until it cleans them up.
    avgdl, refresh = choose_avgdl(qdrant, settings, chunks, set(ids))
    same_avgdl = get_meta(qdrant, settings).get("avgdl") == avgdl
    embedded = {c.chunk_id for c in todo}
    changed = [c for c in chunks if not same_avgdl or c.chunk_id in embedded
               or stored[c.chunk_id].payload != c.model_dump()]
    upsert_chunks(qdrant, settings, changed, [known[c.chunk_id] for c in changed],
                  [encode_document(c.embed_text, avgdl) for c in changed])
    delete_stale(qdrant, settings, ids, keep=[c.chunk_id for c in chunks])
    if refresh:
        n = refresh_sparse(qdrant, settings, avgdl, skip={c.chunk_id for c in chunks})
        log.info("average chunk length moved to %.1f; re-encoded %d other chunks", avgdl, n)
    set_meta(qdrant, settings, avgdl=avgdl)
    version = bump_corpus_version(qdrant, settings)   # cached answers no longer match...
    cache.clear(qdrant, settings)                     # ...so free their space
    log.info("ingested %d documents as %d chunks, %d newly embedded (corpus_version %d)",
             len(docs), len(chunks), len(todo), version)
    return IngestResponse(documents=len(docs), chunks=len(chunks), embedded=len(todo),
                          corpus_version=version, doc_ids=ids)


def choose_avgdl(qdrant: QdrantClient, settings: Settings, new_chunks: list[Chunk],
                 new_doc_ids: set[str]) -> tuple[float, bool]:
    """Pick the average chunk length for BM25 and say whether older chunks need re-encoding.

    The documents being ingested count with their new chunks, all others with their stored
    ones. A partial ingest keeps the stored avgdl (old chunks stay
    comparable) unless the true average has drifted by more than AVGDL_DRIFT.
    """
    others = [p.get("bm25_len") for _, p in scroll_payloads(qdrant, settings, ["bm25_len", "doc_id"])
              if p.get("doc_id") not in new_doc_ids]
    lengths = [c.bm25_len for c in new_chunks] + [n for n in others if n]
    actual = sum(lengths) / len(lengths) if lengths else 1.0
    stored = get_meta(qdrant, settings).get("avgdl")
    if not others:                                   # full ingest: nothing else to keep in step
        return actual, False
    legacy = any(not n for n in others)              # points written before BM25 existed
    if stored is None or legacy or abs(actual - stored) / stored > AVGDL_DRIFT:
        return actual, True
    return float(stored), False


def refresh_sparse(qdrant: QdrantClient, settings: Settings, avgdl: float,
                   skip: set[str]) -> int:
    """Re-encode the BM25 vector of every stored chunk not in `skip`. No Gemini calls."""
    items, lengths = [], {}
    for pid, payload in scroll_payloads(qdrant, settings):
        if pid in skip:
            continue
        chunk = Chunk.model_validate(payload)
        items.append((pid, encode_document(chunk.embed_text, avgdl)))
        if not payload.get("bm25_len"):
            lengths[pid] = doc_length(chunk.embed_text)
    update_sparse(qdrant, settings, items)
    for pid, n in lengths.items():
        qdrant.set_payload(settings.collection, payload={"bm25_len": n}, points=[pid], wait=True)
    return len(items)


def embed_hash(chunk: Chunk, settings: Settings) -> str:
    key = f"{settings.embed_model}|{settings.embed_dim}|{chunk.embed_text}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def stored_points(qdrant: QdrantClient, settings: Settings, chunks: list[Chunk]) -> dict:
    """The points already in Qdrant under these chunks' ids."""
    if not chunks:
        return {}
    points = qdrant.retrieve(settings.collection, ids=[c.chunk_id for c in chunks],
                             with_payload=True, with_vectors=["dense"])
    return {str(p.id): p for p in points}


def reusable_vectors(stored: dict, chunks: list[Chunk]) -> dict[str, list[float]]:
    """Dense vectors of stored chunks whose text and embedding settings have not changed."""
    return {c.chunk_id: p.vector["dense"] for c in chunks
            if (p := stored.get(c.chunk_id)) and (p.payload or {}).get("embed_hash") == c.embed_hash
            and isinstance(p.vector, dict) and "dense" in p.vector}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest a folder of Markdown documents.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--qdrant-mode", choices=["memory", "local", "server"],
                        help="override QDRANT_MODE from .env")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from app.llm import GeminiClient   # the CLI only ingests, so it never loads the reranker
    from app.store import count_points, make_client

    settings = get_settings()
    if args.qdrant_mode:
        settings = settings.model_copy(update={"qdrant_mode": args.qdrant_mode})
    if settings.qdrant_mode == "memory":
        print("Note: QDRANT_MODE=memory keeps the index only while this command runs. "
              "Use --qdrant-mode local to save it to disk.")

    docs = load_folder(args.folder)
    qdrant = make_client(settings)
    try:
        result = ingest_documents(docs, qdrant=qdrant, embedder=GeminiClient(settings),
                                  settings=settings)
        print(f"Ingested {result.documents} documents as {result.chunks} chunks, "
              f"{result.embedded} newly embedded (corpus_version {result.corpus_version}); "
              f"collection now holds {count_points(qdrant, settings)} points.")
    finally:
        qdrant.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
