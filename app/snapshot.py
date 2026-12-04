"""Save the whole index to one file and load it back, so a server can start without Gemini.

Line 1 is the index metadata (BM25 average length, corpus version); each other line is a chunk
with its vectors.
"""
from __future__ import annotations

import json
from pathlib import Path

from qdrant_client import models

from app.config import Settings
from app.store import UPSERT_BATCH, count_points, get_meta, set_meta


def save_index(client, s: Settings, path: Path) -> int:
    points, offset = [], None
    while True:
        page, offset = client.scroll(s.collection, limit=256, offset=offset, with_payload=True,
                                     with_vectors=True)
        points += page
        if offset is None:
            break
    lines = [{"embed_model": s.embed_model, "embed_dim": s.embed_dim, **get_meta(client, s)}]
    for p in sorted(points, key=lambda p: str(p.id)):      # same index, same file
        vector = {"dense": [float(f"{x:.8g}") for x in p.vector["dense"]]}
        if bm25 := p.vector.get("bm25"):
            vector["bm25"] = {"indices": list(bm25.indices), "values": list(bm25.values)}
        lines.append({"id": str(p.id), "vector": vector, "payload": p.payload})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
    return len(points)


def load_index(client, s: Settings, path: Path) -> int:
    """Fill an empty index from the file. An index that already has chunks is left alone."""
    if count_points(client, s):
        return 0
    with path.open(encoding="utf-8") as f:
        meta, *rows = map(json.loads, f)
    made_with = (meta.pop("embed_model"), meta.pop("embed_dim"))
    if made_with != (s.embed_model, s.embed_dim):
        raise ValueError(f"{path} was built with {made_with}, not {s.embed_model}, {s.embed_dim}")
    points = [models.PointStruct(**row) for row in rows]
    for start in range(0, len(points), UPSERT_BATCH):
        client.upsert(s.collection, points=points[start:start + UPSERT_BATCH], wait=True)
    set_meta(client, s, **meta)
    return len(points)
