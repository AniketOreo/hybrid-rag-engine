"""Phase 7: the semantic cache, with a fake Gemini that counts its calls."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import cache
from app.ingest import ingest_documents, load_folder
from app.main import create_app
from app.pipeline import answer
from app.prompts import DONT_KNOW

Q = "What is the default grace period for key rotation?"


def ingest(services):
    ingest_documents(load_folder(Path("data/kb")), qdrant=services.qdrant, embedder=services.llm,
                     settings=services.settings)


@pytest.fixture
def kb(services):
    ingest(services)
    return services


def generated(kb) -> int:
    return len(kb.llm.generate_calls)


def test_repeat_question_is_served_without_generating_again(kb):
    first, second = answer(Q, services=kb), answer(Q, services=kb)
    assert (first.cache_hit, second.cache_hit, generated(kb)) == (False, True, 1)
    assert (second.answer, second.citations) == (first.answer, first.citations)
    assert set(second.latency_ms) == set(first.latency_ms)
    assert second.latency_ms["retrieve"] == second.latency_ms["generate"] == 0


def test_cache_miss_embeds_the_question_only_once(kb):
    before = len(kb.llm.embed_calls)
    answer(Q, services=kb)
    assert len(kb.llm.embed_calls) == before + 1


def test_different_filters_or_mode_never_share_an_answer(kb):
    answer(Q, services=kb)
    assert not answer(Q, filters={"category": "security"}, services=kb).cache_hit
    assert not answer(Q, "dense", services=kb).cache_hit


def test_filter_value_order_does_not_matter(kb):
    answer(Q, filters={"doc_id": ["authentication", "errors"]}, services=kb)
    assert answer(Q, filters={"doc_id": ["errors", "authentication"]}, services=kb).cache_hit


def test_ingest_invalidates_and_empties_the_cache(kb):
    answer(Q, services=kb)
    ingest(kb)
    assert kb.qdrant.count(kb.settings.cache_collection).count == 0
    assert not answer(Q, services=kb).cache_hit


def test_answer_written_during_an_ingest_is_never_served(kb, monkeypatch):
    real = kb.llm.generate

    def slow_generate(question, context):
        ingest(kb)                              # documents change while Gemini is writing
        return real(question, context)

    monkeypatch.setattr(kb.llm, "generate", slow_generate)
    answer(Q, services=kb)
    monkeypatch.undo()
    assert not answer(Q, services=kb).cache_hit


@pytest.mark.parametrize("reply", [DONT_KNOW, "No citation here."])
def test_dont_know_and_uncited_answers_are_not_stored(kb, reply):
    kb.llm.reply = reply
    answer(Q, services=kb)
    assert not answer(Q, services=kb).cache_hit


@pytest.mark.parametrize("options", [{"use_cache": False}, {"debug": True}])
def test_cache_can_be_bypassed(kb, options):
    answer(Q, services=kb, **options)                              # does not write
    assert kb.qdrant.count(kb.settings.cache_collection).count == 0
    answer(Q, services=kb)
    assert not answer(Q, services=kb, **options).cache_hit         # does not read


def test_similar_question_with_different_specifics_is_a_miss(kb):
    kb.settings.cache_threshold = 0.5
    answer(Q, services=kb)
    assert answer("What is the default grace period for rotation?", services=kb).cache_hit
    assert not answer(Q.replace("default", "maximum"), services=kb).cache_hit


def test_expired_answers_and_changed_models_miss(kb):
    answer(Q, services=kb)
    kb.settings.gen_model = "another-model"
    assert not answer(Q, services=kb).cache_hit
    kb.settings.cache_ttl_days = -1
    assert not answer(Q, services=kb).cache_hit


def test_cache_write_failure_does_not_lose_the_answer(kb, monkeypatch):
    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr(cache, "store", fail)
    assert answer(Q, services=kb).answerable


def test_api_use_cache_flag(kb):
    with TestClient(create_app(kb)) as api:
        hits = [api.post("/query", json={"question": Q, **extra}).json()["cache_hit"]
                for extra in ({}, {}, {"use_cache": False})]
    assert hits == [False, True, False]


@pytest.mark.parametrize("a, b, same", [
    ("What does ERR_QUOTA_429 mean?", "What is error err_quota_429?", True),
    ("What does ERR_QUOTA_429 mean?", "What does ERR_CONCURRENCY_429 mean?", False),
    ("What changed in v2.3?", "What changed in v2.4?", False),
    ("Should I retry?", "Shouldn't I retry?", False),
    ("How do I enable failover?", "How do I disable failover?", False),
])
def test_specifics(a, b, same):
    assert (cache.specifics(a) == cache.specifics(b)) is same
