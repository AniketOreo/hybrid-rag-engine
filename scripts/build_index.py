"""Write index/points.jsonl: every chunk with its vectors, so a server can start without Gemini.

    python scripts/build_index.py        (reuses the vectors already in ./qdrant_data)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.ingest import ingest_documents, load_folder  # noqa: E402
from app.llm import GeminiClient  # noqa: E402
from app.snapshot import save_index  # noqa: E402
from app.store import make_client  # noqa: E402

OUT = Path("index/points.jsonl")


def main() -> None:
    s = Settings(qdrant_mode="local", query_max_wait_s=60)
    client = make_client(s)
    try:
        r = ingest_documents(load_folder(Path("data/kb")), qdrant=client,
                             embedder=GeminiClient(s), settings=s)
        n = save_index(client, s, OUT)
    finally:
        client.close()
    print(f"{OUT}: {n} chunks, {r.embedded} newly embedded, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
