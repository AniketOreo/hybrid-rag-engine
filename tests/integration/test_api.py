"""Phase 8: how the API behaves when things go wrong."""
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException

from app.errors import UpstreamBusy
from app.ingest import ingest_documents, load_folder
from app.main import create_app
from app.pipeline import answer

Q = {"question": "What does ERR_QUOTA_429 mean?"}
DOC = {"documents": [{"doc_id": "faq", "category": "guides", "title": "FAQ", "text": "# A\n\nB."}]}


@pytest.fixture
def api(services):
    with TestClient(create_app(services), raise_server_exceptions=False) as client:
        yield client


def ingest(services):
    ingest_documents(load_folder(Path("data/kb")), qdrant=services.qdrant, embedder=services.llm,
                     settings=services.settings)


def fail_with(exc):
    def fail(*args, **kwargs):
        raise exc
    return fail


def test_busy_gemini_is_503_with_retry_after(api, services, monkeypatch):
    monkeypatch.setattr(services.llm, "embed", fail_with(UpstreamBusy("busy", retry_after=11.2)))
    r = api.post("/query", json=Q)
    assert (r.status_code, r.headers["Retry-After"]) == (503, "12")
    assert r.json()["request_id"] == r.headers["X-Request-ID"]


@pytest.mark.parametrize("exc", [KeyError("secret path"), ValueError("secret path")])
def test_unexpected_errors_never_leak_details(api, services, monkeypatch, caplog, exc):
    monkeypatch.setattr(services.llm, "embed", fail_with(exc))
    r = api.post("/query", json=Q)
    assert r.status_code == 500 and "secret" not in r.text
    assert r.json()["request_id"] in caplog.text and "secret path" in caplog.text


def test_unreachable_qdrant_is_503(api, services, monkeypatch):
    error = ResponseHandlingException(ConnectionError("10.0.0.5 refused"))
    monkeypatch.setattr("app.main.get_meta", fail_with(error))
    r = api.get("/health")
    assert r.status_code == 503 and "10.0.0.5" not in r.text


def test_question_length_limit(api):
    assert api.post("/query", json={"question": "x" * 501}).status_code == 422


def test_rate_limit_covers_query_and_search(services):
    services.settings.rate_limit_per_minute = 2
    with TestClient(create_app(services)) as api:
        codes = [api.post(p, json=Q).status_code for p in ("/query", "/search", "/query")]
        assert codes == [200, 200, 429]
        assert int(api.post("/search", json=Q).headers["Retry-After"]) > 0
        assert api.get("/health").status_code == 200


@pytest.mark.parametrize("admin_key, public_demo, header, status", [
    ("", False, None, 200),            # local development
    ("", True, "", 403),               # a public demo without a key stays closed
    ("k", False, None, 403),
    ("k", False, "wrong", 403),
    ("k", True, "k", 200),
])
def test_ingest_needs_the_admin_key(api, services, admin_key, public_demo, header, status):
    services.settings.admin_key, services.settings.public_demo = admin_key, public_demo
    headers = {} if header is None else {"X-Admin-Key": header}
    assert api.post("/ingest", json=DOC, headers=headers).status_code == status


def test_second_ingest_at_the_same_time_is_409(api):
    api.app.state.ingest_lock.acquire()
    assert api.post("/ingest", json=DOC).status_code == 409
    api.app.state.ingest_lock.release()
    assert api.post("/ingest", json=DOC).status_code == 200


def test_every_request_logs_one_json_line(api, services, caplog):
    ingest(services)
    with caplog.at_level(logging.INFO, logger="app.main"):
        r = api.post("/query", json=Q)
    line, = [json.loads(x.message) for x in caplog.records if x.name == "app.main"]
    assert line["request_id"] == r.headers["X-Request-ID"]
    assert (line["path"], line["status"], line["cache_hit"]) == ("/query", 200, False)
    assert "generate" in line["latency_ms"]


def test_embedded_qdrant_survives_concurrent_reads_and_writes(services):
    ingest(services)

    def job(i):
        if i % 30 == 0:
            ingest(services)
        else:
            answer(f"question {i} about quota", services=services)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(job, range(120)))          # re-raises any error from the threads
