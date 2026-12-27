"""Load a folder of your own Markdown or text files into the engine, e.g. a docs repository,
a help-centre export or notes. Run it again whenever they change: unchanged sections are not
embedded again.

    set ADMIN_KEY=...                       (the server's ADMIN_KEY; not needed locally without one)
    python examples/sync_docs.py path/to/docs --url http://localhost:8000

Files may start with front matter (doc_id, title, category). Without it, the doc_id comes from
the file name, the title from the first '# ' heading and the category is the folder name.
"""
import argparse
import os
import re
from pathlib import Path

from ask import DEFAULT_URL, post

SUFFIXES = (".md", ".markdown", ".txt")
BATCH = 500                    # the most documents /ingest takes in one request


def front_matter(text: str) -> tuple[dict, str]:
    lines = text.lstrip("﻿").splitlines()
    if lines and lines[0].strip() == "---" and "---" in (end := [x.strip() for x in lines[1:]]):
        close = end.index("---") + 1
        meta = dict(x.split(":", 1) for x in lines[1:close] if ":" in x)
        return {k.strip(): v.strip() for k, v in meta.items()}, "\n".join(lines[close + 1:])
    return {}, text


def to_document(path: Path, root: Path) -> dict | None:
    meta, body = front_matter(path.read_text(encoding="utf-8"))
    if not body.strip():
        return None
    relative = path.relative_to(root)
    slug = re.sub(r"[^a-z0-9]+", "-", relative.with_suffix("").as_posix().lower()).strip("-")[:64]
    heading = re.search(r"^#\s+(.+?)\s*#*\s*$", body, re.MULTILINE)
    return {"doc_id": meta.get("doc_id") or slug or "document",
            "title": meta.get("title") or (heading.group(1) if heading else path.stem),
            "category": (meta.get("category") or "-".join(relative.parent.parts)
                         or "docs")[:64],
            "text": body, "source": relative.as_posix()}


def collect(root: Path) -> list[dict]:
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file())
    return [d for d in (to_document(p, root) for p in files) if d]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()

    docs = collect(args.folder)
    if not docs:
        raise SystemExit(f"no .md or .txt files with text in {args.folder}")
    headers = {"X-Admin-Key": os.environ["ADMIN_KEY"]} if os.environ.get("ADMIN_KEY") else {}
    for start in range(0, len(docs), BATCH):
        r = post(args.url, "/ingest", {"documents": docs[start:start + BATCH]}, headers)
        print(f"{r['documents']} documents -> {r['chunks']} sections, "
              f"{r['embedded']} newly embedded (version {r['corpus_version']})")


if __name__ == "__main__":
    main()
