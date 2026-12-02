"""Heading-aware Markdown chunker.

1. Split the document at headings (# to ###), remembering each section's heading path.
   Lines inside code fences are never headings, so '# comment' in a code block is safe.
2. Merge sections below chunk_min_tokens into a neighbour that shares a parent heading.
3. Split sections above chunk_max_tokens at blank-line paragraph breaks, never inside a
   code fence, carrying the last paragraph over as overlap.

Chunk IDs are uuid5(doc_id:index), so the same document always produces the same IDs.
"""
from __future__ import annotations

import math
import re
import uuid
from dataclasses import dataclass

from app.schemas import Chunk, Document

HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")
CHUNK_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "hybrid-rag-engine/chunks")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def chunk_id(doc_id: str, index: int) -> str:
    return str(uuid.uuid5(CHUNK_NAMESPACE, f"{doc_id}:{index}"))


@dataclass
class Section:
    path: list[str]
    body: str


def split_sections(markdown: str) -> list[Section]:
    """Cut the document at headings. Each section keeps its full heading path."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    path: list[str] = []
    buf: list[str] = []
    in_fence = False

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(path[:], body))

    for line in markdown.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else HEADING.match(line)
        if match:
            flush()
            level, title = len(match.group(1)), match.group(2)
            stack = [h for h in stack if h[0] < level] + [(level, title)]
            path = [t for _, t in stack]
            buf = []
        else:
            buf.append(line)
    flush()
    return sections


def _common_prefix(a: list[str], b: list[str]) -> list[str]:
    out = []
    for x, y in zip(a, b):
        if x != y:
            break
        out.append(x)
    return out


def _render(section: Section, base: list[str]) -> str:
    """Section body, with the headings below `base` written back in as Markdown headings."""
    extra = section.path[len(base):]
    heads = "\n".join(f"{'#' * (len(base) + i + 1)} {h}" for i, h in enumerate(extra))
    return f"{heads}\n\n{section.body}" if heads else section.body


def _join(a: Section, b: Section) -> Section:
    if b.path[:len(a.path)] == a.path:
        # a is b's parent (e.g. a short intro under the title): keep b's more specific path
        return Section(b.path, f"{a.body}\n\n{_render(b, b.path)}")
    base = _common_prefix(a.path, b.path)
    return Section(base, f"{_render(a, base)}\n\n{_render(b, base)}")


def merge_small(sections: list[Section], min_tokens: int) -> list[Section]:
    """Merge a too-small section into the next (or previous) section under the same parent."""
    out = list(sections)
    i = 0
    while i < len(out):
        if estimate_tokens(out[i].body) >= min_tokens or len(out) == 1:
            i += 1
        elif i + 1 < len(out) and _common_prefix(out[i].path, out[i + 1].path):
            out[i:i + 2] = [_join(out[i], out[i + 1])]      # re-check the merged section
        elif i > 0 and _common_prefix(out[i - 1].path, out[i].path):
            out[i - 1:i + 1] = [_join(out[i - 1], out[i])]
        else:
            i += 1
    return out


def split_blocks(body: str) -> list[str]:
    """Paragraphs separated by blank lines. A fenced code block always stays in one block."""
    blocks: list[str] = []
    cur: list[str] = []
    in_fence = False
    for line in body.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if cur:
                blocks.append("\n".join(cur))
                cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def split_large(body: str, max_tokens: int) -> list[str]:
    """Pack paragraphs into pieces of at most max_tokens, with one paragraph of overlap.

    A single paragraph, table or code block larger than max_tokens becomes its own piece
    rather than being cut in half.
    """
    if estimate_tokens(body) <= max_tokens:
        return [body]
    pieces: list[str] = []
    cur: list[str] = []
    for block in split_blocks(body):
        if cur and estimate_tokens("\n\n".join(cur + [block])) > max_tokens:
            pieces.append("\n\n".join(cur))
            last = cur[-1]
            overlap_fits = (len(cur) > 1 and estimate_tokens(last) <= max_tokens // 3
                            and estimate_tokens(f"{last}\n\n{block}") <= max_tokens)
            cur = [last] if overlap_fits else []
        cur.append(block)
    if cur:
        pieces.append("\n\n".join(cur))
    return pieces


def chunk_document(doc: Document, max_tokens: int = 350, min_tokens: int = 40) -> list[Chunk]:
    sections = merge_small(split_sections(doc.text), min_tokens)
    chunks: list[Chunk] = []
    for section in sections:
        path = section.path or [doc.title]
        for piece in split_large(section.body, max_tokens):
            index = len(chunks)
            chunks.append(Chunk(
                chunk_id=chunk_id(doc.doc_id, index),
                doc_id=doc.doc_id,
                source=doc.source,
                category=doc.category,
                title=doc.title,
                chunk_index=index,
                heading_path=path,
                text=piece,
                token_count=estimate_tokens(piece),
            ))
    return chunks
