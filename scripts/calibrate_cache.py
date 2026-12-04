"""Measure how well the cache tells "same answer" from "different answer" question pairs.

    python scripts/calibrate_cache.py        (one Gemini request, ~95 short texts)

The "tune" pairs were used to design the cache rules; the "check" pairs only to test them.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.cache import specifics  # noqa: E402
from app.config import Settings  # noqa: E402
from app.llm import GeminiClient  # noqa: E402

PAIRS = Path("data/cache/question_pairs.jsonl")
THRESHOLDS = (0.85, 0.90, 0.92, 0.95, 0.97)


def report(split: str, rows: list[dict]) -> None:
    print(f"== {split} ==")
    print("sim    label      specifics  questions")
    for p in sorted(rows, key=lambda p: -p["sim"]):
        match = "match" if p["match"] else "differ"
        print(f"{p['sim']:.3f}  {p['label']:9}  {match:9}  {p['a']}  |  {p['b']}")
    print("           paraphrases reused    wrong answers reused")
    print("threshold  alone  +specifics     alone  +specifics")
    for t in THRESHOLDS:
        cells = []
        for label in ("same", "different"):
            group = [p for p in rows if p["label"] == label]
            over = [p for p in group if p["sim"] >= t]
            cells.append(f"{len(over)}/{len(group)}")
            cells.append(f"{sum(p['match'] for p in over)}/{len(group)}")
        print(f"{t:<9.2f}  {cells[0]:5}  {cells[1]:13}  {cells[2]:5}  {cells[3]}")
    print()


def main() -> None:
    pairs = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line]
    texts = sorted({p[k] for p in pairs for k in "ab"})
    vecs = dict(zip(texts, GeminiClient(Settings(query_max_wait_s=60)).embed(texts, "RETRIEVAL_QUERY")))
    for p in pairs:
        p["sim"] = float(np.dot(vecs[p["a"]], vecs[p["b"]]))
        p["match"] = specifics(p["a"]) == specifics(p["b"])
    for split in ("tune", "check"):
        report(split, [p for p in pairs if p["split"] == split])


if __name__ == "__main__":
    main()
