"""Run the frozen questions through each retrieval mode and write a report card.

    python -m eval.run_eval                       # all three modes, with answers and judge
    python -m eval.run_eval --retrieval-only      # fast: no answers, no judge
    python -m eval.run_eval --kb my_docs --questions my_exam.jsonl --unanswerable none.jsonl

Uses its own in-memory index, so the live index is never touched, and runs the same retrieve()
and answer() as the API, with the semantic cache off.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import get_args

from app.chunking import estimate_tokens
from app.config import Settings
from app.errors import NotConfigured
from app.ingest import ingest_documents, load_folder
from app.llm import GeminiClient
from app.pipeline import answer
from app.prompts import format_context
from app.retrieval import retrieve
from app.schemas import Hit, Mode
from app.services import Services, build_services
from eval.judge import faithfulness
from eval.llm_cache import CachedLLM, QuotaUsedUp
from eval.metrics import first_rank, recall_at_k, reciprocal_rank
from eval.report import build_report, to_markdown, write_report

KB = Path("data/kb")
QUESTIONS = Path("data/eval/questions.jsonl")
UNANSWERABLE = Path("data/eval/unanswerable.jsonl")
KS = (1, 3, 5)
MODES = get_args(Mode)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def tokens(hits: list[Hit]) -> int:
    return sum(estimate_tokens(h.text) for h in hits)


def retrieval_scores(q: dict, final: list[Hit]) -> dict:
    docs = [{h.doc_id} for h in final]
    sections = [{(h.doc_id, name) for name in h.heading_path} for h in final]
    gold_docs = set(q["gold_doc_ids"])
    gold_sections = set(zip(q["gold_doc_ids"], q["gold_sections"], strict=True))
    out = {}
    for level, found, gold in (("doc", docs, gold_docs), ("section", sections, gold_sections)):
        rank = first_rank(found, gold)
        out[level] = {**{f"recall@{k}": recall_at_k(found, gold, k) for k in KS},
                      "rank": rank, "rr": reciprocal_rank(rank)}
    return out


def evaluate(services: Services, questions: list[dict], unanswerable: list[dict],
             modes: list[Mode], repeats: int, generate: bool) -> list[dict]:
    """One row per question per mode. services.llm must be a CachedLLM (or a fake like it)."""
    llm = services.llm
    for mode in modes:                                   # warm-up: not measured
        retrieve(questions[0]["question"], mode, services=services)

    rows = []
    for mode in modes:
        for q in questions + unanswerable:
            graded = "gold_doc_ids" in q
            if not graded and not generate:
                continue
            print(f"{mode:14} {q['id']}", flush=True)
            llm.start_question()
            result = retrieve(q["question"], mode, q.get("filters"), services=services)
            embed_ms = llm.ms["embed"]
            runs = [result] + [retrieve(q["question"], mode, q.get("filters"), services=services,
                                        query_vector=result.query_vector)
                               for _ in range(repeats - 1)]
            search_ms = [r.timings["retrieve_ms"] + r.timings.get("rerank_ms", 0) for r in runs]
            row = {"mode": mode, "id": q["id"], "type": q.get("type", "unanswerable"),
                   "question": q["question"], "search_ms": search_ms,
                   "context_tokens": tokens(result.final),
                   "candidate_tokens": tokens(result.candidates),
                   "retrieved": [f"{h.doc_id} | {h.breadcrumb}" for h in result.final]}
            if graded:
                row |= {"gold": list(zip(q["gold_doc_ids"], q["gold_sections"])),
                        **retrieval_scores(q, result.final)}
            if generate:
                llm.start_question()
                r = answer(q["question"], mode, q.get("filters"), services=services,
                           use_cache=False)
                row |= {"answer": r.answer, "answerable": r.answerable,
                        "citations": len(r.citations),
                        "total_ms": embed_ms + sorted(search_ms)[len(search_ms) // 2]
                        + llm.ms["generate"]}
                if graded and r.answerable:
                    row["context"] = format_context(result.final)
            rows.append(row)
    return rows


def judge_rows(llm: CachedLLM, rows: list[dict]) -> None:
    """Runs last, so a used-up judge quota can't stop the other measurements."""
    for row in [r for r in rows if "context" in r]:
        print(f"judge {row['mode']:14} {row['id']}", flush=True)
        verdict = llm.judge(row["question"], row["context"], row["answer"])
        row |= {"faithfulness": faithfulness(verdict),
                "claims": [c.model_dump() for c in verdict.claims]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modes", default=",".join(MODES), help="comma-separated")
    parser.add_argument("--repeats", type=int, default=3, help="timed searches per question")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--kb", type=Path, default=KB, help="folder of .md files with front matter")
    parser.add_argument("--questions", type=Path, default=QUESTIONS, help="the exam, one JSON per line")
    parser.add_argument("--unanswerable", type=Path, default=UNANSWERABLE,
                        help="questions the documents can't answer, one JSON per line")
    args = parser.parse_args(argv)
    modes = args.modes.split(",")
    if unknown := set(modes) - set(MODES):
        parser.error(f"unknown mode(s) {sorted(unknown)}; choose from {list(MODES)}")
    logging.getLogger("app").setLevel(logging.CRITICAL)   # busy errors are reported by CachedLLM

    # One try per call: CachedLLM does the waiting, so retries don't count as latency
    settings = Settings(qdrant_mode="memory", gemini_attempts=1, gemini_timeout_s=120)
    services = build_services(settings, load_reranker="hybrid_rerank" in modes)
    services.llm = llm = CachedLLM(GeminiClient(settings), Path(".eval_cache"))
    try:
        ingest_documents(load_folder(args.kb), qdrant=services.qdrant, embedder=llm,
                         settings=settings)
        rows = evaluate(services, load_jsonl(args.questions), load_jsonl(args.unanswerable), modes,
                        args.repeats, generate=not args.retrieval_only)
        try:
            judge_rows(llm, rows)
        except (QuotaUsedUp, NotConfigured) as e:
            print(f"\nJudging is not finished: {e}")
    except QuotaUsedUp as e:
        print(f"\nStopped: {e}")
        return 1
    report = build_report(rows, settings)
    print("\n" + to_markdown(report))
    print(f"\nAPI calls made: {llm.api_calls}. Saved to {write_report(report, args.reports)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
