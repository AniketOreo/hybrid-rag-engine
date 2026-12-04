"""Write demo/examples.json: real answers to a few questions, shown when Gemini can't answer.

    python scripts/build_examples.py     (needs index/points.jsonl and GEMINI_API_KEY)
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.demo import EXAMPLES  # noqa: E402
from app.pipeline import answer  # noqa: E402
from app.services import build_services  # noqa: E402
from app.snapshot import load_index  # noqa: E402
from app.store import ensure_collections  # noqa: E402

QUESTIONS = [
    "How do I rotate an API key without downtime?",
    "What does ERR_REGION_LOCKED mean?",
    "How do I check that a webhook really came from Orbitly?",
    "What happens when I send too many requests?",
    "Is it safe to retry a request that timed out?",
    "Does Orbitly have an Android app?",
]
SHOWN = 10      # chunks kept from each list; the website shows fewer


def main() -> None:
    s = Settings(qdrant_mode="memory", query_max_wait_s=60)
    services = build_services(s, load_reranker=False)
    ensure_collections(services.qdrant, s)
    load_index(services.qdrant, s, Path("index/points.jsonl"))
    saved = []
    for q in QUESTIONS:
        r = answer(q, services=services, debug=True)
        for name in ("candidates", "dense_hits", "sparse_hits"):
            setattr(r.trace, name, getattr(r.trace, name)[:SHOWN])
        saved.append({"question": q, "saved_at": datetime.now(timezone.utc).date().isoformat(),
                      "response": r.model_dump(exclude={"saved_at"})})
        print(f"- {q}\n  {r.answer}\n")
    EXAMPLES.parent.mkdir(exist_ok=True)
    EXAMPLES.write_text(json.dumps(saved, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8", newline="\n")
    print(f"{EXAMPLES}: {EXAMPLES.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
