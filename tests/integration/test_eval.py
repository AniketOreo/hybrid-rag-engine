"""Phase 9: the evaluation harness, with a fake Gemini, judge and reranker."""
import json
from pathlib import Path

import pytest

from app.errors import UpstreamBusy
from app.ingest import ingest_documents, load_folder
from app.prompts import DONT_KNOW
from eval import llm_cache
from eval.llm_cache import CachedLLM, QuotaUsedUp
from eval.report import build_report, to_markdown, write_report
from eval.run_eval import (MODES, QUESTIONS, UNANSWERABLE, evaluate, judge_rows,
                           load_jsonl)
from tests.fakes import FakeReranker


@pytest.fixture(autouse=True)
def embedded_qdrant(monkeypatch):
    """The harness always uses embedded Qdrant, where a re-run gives exactly the same results.
    A server may order equally scored chunks differently, which would change the prompts."""
    monkeypatch.delenv("TEST_QDRANT_URL", raising=False)


@pytest.fixture
def cached(services, tmp_path, monkeypatch):
    monkeypatch.setattr(llm_cache, "ask_judge", lambda settings, prompt: {"claims": [
        {"claim": "a", "evidence": "a", "supported": True}, {"claim": "b", "supported": False}]})
    fake = services.llm
    fake.s = services.settings

    def make():
        return CachedLLM(fake, tmp_path / "cache", sleep=lambda s: None)
    return make


def run(services, llm, judge=True):
    services.llm, services.reranker = llm, FakeReranker()
    ingest_documents(load_folder(Path("data/kb")), qdrant=services.qdrant, embedder=llm,
                     settings=services.settings)
    rows = evaluate(services, load_jsonl(QUESTIONS), load_jsonl(UNANSWERABLE), list(MODES),
                    repeats=2, generate=True)
    if judge:
        judge_rows(llm, rows)
    return rows


def test_half_judged_modes_report_no_faithfulness(services, cached):
    llm = cached()
    rows = run(services, llm, judge=False)
    judge_rows(llm, rows[:20])                   # all of dense, two questions of hybrid
    report = build_report(rows, services.settings)
    assert report["summary"]["dense"]["faithfulness"] == 0.5
    assert report["summary"]["hybrid"]["faithfulness"] is None
    assert "`hybrid` (2/15 answers judged)" in to_markdown(report)
    assert "context" not in report["rows"][0]


def test_full_run_writes_a_report_and_a_rerun_is_free(services, cached, tmp_path):
    llm = cached()
    rows = run(services, llm)
    assert len(rows) == 3 * (15 + 3) and llm.api_calls > 0

    report = build_report(rows, services.settings)
    saved = json.loads(write_report(report, tmp_path).read_text(encoding="utf-8"))
    assert set(saved["summary"]) == set(MODES)
    s = saved["summary"]["hybrid"]
    assert s["faithfulness"] == 0.5 and s["claims_supported"] == "15/30"
    assert s["correctly_refused"] == "0/3"                  # the fake always answers
    assert "Section MRR" in to_markdown(saved)

    again = cached()
    run(services, again)
    assert again.api_calls == 0


def test_refusals_are_counted_and_not_judged(services, cached):
    services.llm.reply = DONT_KNOW
    s = build_report(run(services, cached()), services.settings)["summary"]["dense"]
    assert (s["faithfulness"], s["wrongly_refused"], s["correctly_refused"]) == (None, "15/15", "3/3")


def test_asking_the_same_thing_again_is_a_new_call(services, cached):
    """answer() asks once more when citations are missing; a saved reply would defeat that."""
    llm = cached()
    llm.generate("q", "c"), llm.generate("q", "c")
    assert llm.api_calls == 2
    llm.start_question()
    llm.generate("q", "c")
    assert llm.api_calls == 2


def test_busy_gemini_is_waited_for_but_a_used_up_daily_quota_stops(services, cached, monkeypatch):
    replies = [UpstreamBusy("busy", retry_after=5), "ok"]

    def generate(question, context):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(services.llm, "generate", generate)
    llm = cached()
    assert llm.generate("q", "c") == "ok"
    replies.append(UpstreamBusy("busy", retry_after=3600))
    with pytest.raises(QuotaUsedUp):
        llm.generate("q2", "c")
