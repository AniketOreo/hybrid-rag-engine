"""Can the judge catch mistakes? Change one number in each real exam answer and count how many
of the now-wrong answers it flags. Run after `python -m eval.run_eval` (answers are reused).

    python scripts/check_judge.py
"""
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.ingest import ingest_documents, load_folder  # noqa: E402
from app.llm import GeminiClient  # noqa: E402
from app.services import build_services  # noqa: E402
from eval.llm_cache import CachedLLM  # noqa: E402
from eval.run_eval import KB, QUESTIONS, evaluate, load_jsonl  # noqa: E402

# A plain number: not a citation like [1] and not part of a name like ERR_QUOTA_429 or v2.3
NUMBER = re.compile(r"(?<![\w\[.,-])(?<!\[\d, )\d+(?![\w\].,]*[\w\]])")


def plant_mistake(answer: str, context: str) -> tuple[str, str] | None:
    """(changed answer, "old -> new"), or None if the answer has no plain number."""
    m = NUMBER.search(answer)
    if not m:
        return None
    new = int(m[0]) * 3 + 1
    while str(new) in context:        # the new number must be wrong everywhere
        new += 1
    return answer[:m.start()] + str(new) + answer[m.end():], f"{m[0]} -> {new}"


def main() -> None:
    logging.getLogger("app").setLevel(logging.CRITICAL)
    settings = Settings(qdrant_mode="memory", gemini_attempts=1, gemini_timeout_s=120)
    services = build_services(settings, load_reranker=False)
    services.llm = llm = CachedLLM(GeminiClient(settings), Path(".eval_cache"))
    ingest_documents(load_folder(KB), qdrant=services.qdrant, embedder=llm, settings=settings)
    rows = evaluate(services, load_jsonl(QUESTIONS), [], ["dense"], repeats=1, generate=True)

    caught = planted = 0
    for row in rows:
        changed = plant_mistake(row["answer"], row["context"])
        if not changed:
            continue
        answer, change = changed
        verdict = llm.judge(row["question"], row["context"], answer)
        flagged = [c.claim for c in verdict.claims if not c.supported]
        planted += 1
        caught += bool(flagged)
        print(f"{'caught' if flagged else 'MISSED'}  {row['id']}  {change}  {flagged[:1]}", flush=True)
    print(f"\nCaught {caught} of {planted} planted mistakes")


if __name__ == "__main__":
    main()
