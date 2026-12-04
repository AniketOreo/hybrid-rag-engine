"""Turn the [n] markers in an answer into citations of the chunks that were really sent."""
from __future__ import annotations

import re

from app.schemas import Citation, Hit

# [1], [1, 3], [1][3]
CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# The same, plus leading space; not directly after a word, so code like items[9] is left alone
REMOVABLE = re.compile(r"(\s*)(?<!\w)\[(\d+(?:\s*,\s*\d+)*)\]")


def _numbers(group: str) -> list[int]:
    return [int(x) for x in group.split(",")]


def extract_citations(answer: str, hits: list[Hit]) -> list[Citation]:
    """One citation per cited source, in order of first use. Invalid numbers are ignored."""
    out: dict[int, Citation] = {}
    for group in CITE.findall(answer):
        for n in _numbers(group):
            if 1 <= n <= len(hits) and n not in out:
                h = hits[n - 1]
                out[n] = Citation(n=n, chunk_id=h.chunk_id, doc_id=h.doc_id, source=h.source,
                                  section=h.breadcrumb, snippet=h.text[:200])
    return list(out.values())


def drop_invalid_markers(answer: str, source_count: int) -> str:
    """Remove markers such as [9] that point at a source the model was never given."""
    def fix(m: re.Match) -> str:
        numbers = _numbers(m.group(2))
        valid = [n for n in numbers if 1 <= n <= source_count]
        if len(valid) == len(numbers):
            return m.group(0)
        return f"{m.group(1)}[{', '.join(map(str, valid))}]" if valid else ""
    return REMOVABLE.sub(fix, answer)
