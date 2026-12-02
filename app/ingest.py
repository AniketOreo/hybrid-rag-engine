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

from app.chunking import chunk_document
from app.config import Settings, get_settings
from app.frontmatter import parse_front_matter
from app.llm import Embedder
from app.schemas import Chunk, Document, IngestResponse
from app.store import bump_corpus_version, delete_doc, ensure_collections, upsert_chunks

log = logging.getLogger(__name__)


def parse_markdown(text: str, source: str) -> Document:
    meta, body = parse_front_matter(text)
    if meta is None:
        raise ValueError(f"{source}: missing front matter (doc_id, category, title)")
    missing = [k for k in ("doc_id", "category", "title") if not meta.get(k)]
    if missing:
        raise ValueError(f"{source}: front matter missing {', '.join(missing)}")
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
        raise ValueError(f"no .md files in {_display_path(folder)}")
    return [parse_markdown(p.read_text(encoding="utf-8"), _display_path(p)) for p in files]


def resolve_ingest_path(raw: str, root: str) -> Path:
    """Only allow folders inside the configured ingest root (no '../../etc')."""
    root_path = Path(root).resolve()
    folder = Path(raw).resolve()
    if not folder.is_relative_to(root_path):
        raise ValueError(f"path must be inside '{root}'")
    if not folder.is_dir():
        raise ValueError(f"'{raw}' is not a folder")
    return folder


def ingest_documents(docs: list[Document], *, qdrant: QdrantClient, embedder: Embedder,
                     settings: Settings) -> IngestResponse:
    ids = [d.doc_id for d in docs]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate doc_id(s): {', '.join(dupes)}")

    ensure_collections(qdrant, settings)
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, settings.chunk_max_tokens, settings.chunk_min_tokens))
    for c in chunks:
        c.embed_hash = embed_hash(c, settings)

    # Embed before deleting anything, so a failed Gemini call leaves the old index intact.
    # Chunks whose text, model and dimension are unchanged reuse their stored vector.
    known = stored_vectors(qdrant, settings, chunks)
    todo = [c for c in chunks if c.chunk_id not in known]
    fresh = embedder.embed([c.embed_text for c in todo], "RETRIEVAL_DOCUMENT") if todo else []
    known.update({c.chunk_id: v for c, v in zip(todo, fresh)})
    dense = [known[c.chunk_id] for c in chunks]

    for doc_id in ids:  # replace, don't duplicate, when a document is ingested again
        delete_doc(qdrant, settings, doc_id)
    upsert_chunks(qdrant, settings, chunks, dense)
    version = bump_corpus_version(qdrant, settings)
    log.info("ingested %d documents as %d chunks, %d newly embedded (corpus_version %d)",
             len(docs), len(chunks), len(todo), version)
    return IngestResponse(documents=len(docs), chunks=len(chunks), embedded=len(todo),
                          corpus_version=version, doc_ids=ids)


def embed_hash(chunk: Chunk, settings: Settings) -> str:
    key = f"{settings.embed_model}|{settings.embed_dim}|{chunk.embed_text}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def stored_vectors(qdrant: QdrantClient, settings: Settings,
                   chunks: list[Chunk]) -> dict[str, list[float]]:
    """Dense vectors already in Qdrant for chunks whose embed_hash has not changed."""
    if not chunks:
        return {}
    wanted = {c.chunk_id: c.embed_hash for c in chunks}
    points = qdrant.retrieve(settings.collection, ids=list(wanted),
                             with_payload=["embed_hash"], with_vectors=["dense"])
    return {str(p.id): p.vector["dense"] for p in points
            if (p.payload or {}).get("embed_hash") == wanted.get(str(p.id))
            and isinstance(p.vector, dict) and "dense" in p.vector}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest a folder of Markdown documents.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--qdrant-mode", choices=["memory", "local", "server"],
                        help="override QDRANT_MODE from .env")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from app.llm import GeminiClient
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
