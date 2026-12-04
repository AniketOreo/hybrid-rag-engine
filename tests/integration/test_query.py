"""Phase 6: POST /query with a fake Gemini."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.ingest import ingest_documents, load_folder
from app.llm import GenerationError
from app.main import create_app
from app.prompts import DONT_KNOW

QUESTION = "What does ERR_REGION_LOCKED mean?"
STAGES = {"embed", "cache_lookup", "retrieve", "rerank", "generate", "total"}


@pytest.fixture
def api(services):
    ingest_documents(load_folder(Path("data/kb")), qdrant=services.qdrant, embedder=services.llm,
                     settings=services.settings)
    with TestClient(create_app(services)) as client:
        yield client


def test_query_returns_answer_citations_and_timings(api, services):
    services.llm.reply = "It is locked [1]. See also [2][9]."
    body = api.post("/query", json={"question": QUESTION, "debug": True}).json()
    assert body["answer"] == "It is locked [1]. See also [2]."
    assert body["answerable"] is True and body["cache_hit"] is False
    assert body["mode"] == "hybrid"
    final = body["trace"]["final"]
    assert [c["chunk_id"] for c in body["citations"]] == [h["chunk_id"] for h in final[:2]]
    assert set(body["latency_ms"]) == STAGES


def test_prompt_holds_exactly_the_final_k_sources(api, services):
    assert api.post("/query", json={"question": QUESTION}).json()["trace"] is None
    (question, context), = services.llm.generate_calls
    assert question == QUESTION
    assert context.count("<source id=") == services.settings.final_k


def test_dont_know_is_not_answerable(api, services):
    services.llm.reply = DONT_KNOW
    body = api.post("/query", json={"question": "Is there a GraphQL API?"}).json()
    assert (body["answerable"], body["citations"], body["answer"]) == (False, [], DONT_KNOW)


def test_empty_retrieval_never_calls_gemini_to_generate(api, services):
    body = api.post("/query", json={"question": QUESTION, "filters": {"category": "nope"}}).json()
    assert body["answer"] == DONT_KNOW and body["answerable"] is False
    assert services.llm.generate_calls == []
    assert set(body["latency_ms"]) == STAGES


def test_answer_without_citations_is_flagged(api, services):
    services.llm.reply = "Trust me."
    body = api.post("/query", json={"question": QUESTION}).json()
    assert body["citations"] == [] and any("unverified" in n for n in body["notes"])


def test_missing_citations_are_asked_for_once_more(api, services, monkeypatch):
    replies = iter(["No citation.", "Cited [1]."])
    monkeypatch.setattr(services.llm, "generate", lambda question, context: next(replies))
    body = api.post("/query", json={"question": QUESTION}).json()
    assert body["answer"] == "Cited [1]." and len(body["citations"]) == 1


def test_generation_failure_is_502(api, services, monkeypatch):
    def fail(question, context):
        raise GenerationError("cut off")
    monkeypatch.setattr(services.llm, "generate", fail)
    assert api.post("/query", json={"question": QUESTION}).status_code == 502
