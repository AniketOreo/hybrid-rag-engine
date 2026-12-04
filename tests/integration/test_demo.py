"""The demo website's endpoints, the saved answers and the index file."""
import json
import re
import time

import pytest
from fastapi.testclient import TestClient

from app import demo
from app.errors import DailyLimitReached, UpstreamBusy
from app.main import create_app
from app.ratelimit import DailyLimit
from app.snapshot import load_index, save_index
from app.sparse import encode_query
from app.store import count_points, delete_stale, get_meta, hybrid_search, set_meta
from tests.fakes import FakeReranker

DOC = {"doc_id": "keys", "category": "auth", "title": "Keys",
       "text": "# Keys\n\n## Rotation\n\nRotate a key in settings.\n\n## Limits\n\nERR_LIMIT means slow down."}
Q = {"question": "How do I rotate a key?"}


@pytest.fixture
def api(services):
    services.settings.public_demo = True
    services.settings.admin_key = "secret"
    services.reranker = FakeReranker()
    with TestClient(create_app(services)) as client:
        r = client.post("/ingest", json={"documents": [DOC]}, headers={"X-Admin-Key": "secret"})
        assert r.status_code == 200
        yield client


@pytest.fixture
def saved(monkeypatch):
    response = {"answer": "Saved [1].", "citations": [], "answerable": True, "mode": "hybrid",
                "latency_ms": {"total": 5.0}}
    monkeypatch.setattr(demo, "load_examples", lambda: [
        {"question": Q["question"], "saved_at": "2026-12-04", "response": response}])


def busy(*args):
    raise UpstreamBusy("Gemini is busy")


def test_page_loads_only_files_that_exist(api):
    page = api.get("/")
    assert page.status_code == 200 and "default-src 'self'" in page.headers["Content-Security-Policy"]
    files = set(re.findall(r'"(/static/[^"]+)"', page.text))
    for name in ("ask", "dom", "evaluation", "map", "stats", "work"):
        files.add(f"/static/{name}.js")
    for source in list(files):
        if source.endswith(".js"):
            files |= {f"/static/{f}" for f in re.findall(r'from "\./([^"]+)"', api.get(source).text)}
    assert len(files) > 8
    assert [f for f in sorted(files) if api.get(f).status_code != 200] == []


def test_debug_trace_has_every_list(api):
    trace = api.post("/query", json={**Q, "mode": "hybrid_rerank", "debug": True}).json()["trace"]
    for name in ("dense_hits", "sparse_hits", "candidates", "final"):
        assert trace[name][0]["chunk_id"] and trace[name][0]["rank"] == 1
    assert trace["final"][0]["prev_rank"]


def test_stats_count_and_time_questions(api, services, monkeypatch):
    def slow(*args):
        time.sleep(0.01)
        return "Answer [1]."
    monkeypatch.setattr(services.llm, "generate", slow)
    api.post("/query", json=Q)
    api.post("/query", json=Q)                       # the same question: from the cache
    monkeypatch.setattr(services.llm, "embed", busy)
    api.post("/query", json={"question": "new"})
    s = api.get("/stats").json()
    assert (s["questions"], s["cache_hits"], s["errors"], s["refused"]) == (3, 1, 1, 0)
    assert s["latency_ms"]["total"]["requests"] == 2
    assert s["latency_ms"]["generate"]["requests"] == 1        # the cache hit wrote nothing
    assert "rerank" not in s["latency_ms"]


def test_saved_answer_when_gemini_fails(api, services, saved, monkeypatch):
    monkeypatch.setattr(services.llm, "generate", busy)
    r = api.post("/query", json={"question": "how do I  ROTATE a key?"})
    assert r.status_code == 200 and r.json()["answer"] == "Saved [1]."
    assert r.json()["saved_at"] == "2026-12-04"
    assert api.post("/query", json={"question": "What does ERR_LIMIT mean?"}).status_code == 503
    s = api.get("/stats").json()
    assert (s["saved_answers"], s["errors"]) == (1, 1)


def test_saved_answers_are_only_for_the_public_demo(api, services, saved, monkeypatch):
    services.settings.public_demo = False            # a real failure must not be hidden
    monkeypatch.setattr(services.llm, "generate", busy)
    assert api.post("/query", json=Q).status_code == 503


def test_daily_limit(api, services, saved):
    services.daily = DailyLimit(1)
    assert api.post("/query", json={"question": "What does ERR_LIMIT mean?"}).status_code == 200
    r = api.post("/query", json={"question": "Where are the settings?"})
    assert r.status_code == 503 and "tomorrow" in r.json()["detail"]
    assert api.post("/query", json=Q).json()["saved_at"]
    assert len(services.llm.generate_calls) == 1
    assert api.post("/query", json={"question": "What does ERR_LIMIT mean?"}).json()["cache_hit"]


def test_daily_limit_starts_again_the_next_day():
    day = [1]
    limit = DailyLimit(1, today=lambda: day[0])
    limit.take()
    with pytest.raises(DailyLimitReached):
        limit.take()
    day[0] = 2
    limit.take()


def test_rate_limit_uses_the_proxy_header_only_when_configured(services):
    services.settings.rate_limit_per_minute = 1

    def codes(api):
        return [api.post("/search", json=Q, headers={"CF-Connecting-IP": ip}).status_code
                for ip in ("1.1.1.1", "2.2.2.2")]
    with TestClient(create_app(services)) as api:
        assert codes(api) == [200, 429]              # a visitor could have made the header up
    services.settings.client_ip_header = "CF-Connecting-IP"
    with TestClient(create_app(services)) as api:
        assert codes(api) == [200, 200]


def test_examples(api, saved):
    assert api.get("/examples").json() == [Q["question"]]
    assert api.get("/examples/0").json()["answer"] == "Saved [1]."
    assert api.get("/examples/1").status_code == api.get("/examples/-1").status_code == 404


def test_committed_examples_match_the_committed_index():
    """Rebuild demo/examples.json after changing the documents."""
    demo.load_examples.cache_clear()
    with open("index/points.jsonl", encoding="utf-8") as f:
        ids = {json.loads(line).get("id") for line in f}
    examples = demo.load_examples()
    assert len(examples) >= 5
    for e in examples:
        assert {h["chunk_id"] for h in e["response"]["trace"]["final"]} <= ids


def test_evaluation_report(api, monkeypatch, tmp_path):
    assert "summary" in api.get("/eval/latest").json()
    monkeypatch.setattr(demo, "REPORT", tmp_path / "none.json")
    assert api.get("/eval/latest").status_code == 404


def test_map_follows_the_documents(api):
    before = api.get("/map").json()
    assert [p["section"] for p in before] == ["Keys"]
    assert all(len(p["xyz"]) == 3 and max(map(abs, p["xyz"])) <= 1 for p in before)
    extra = {**DOC, "doc_id": "more", "title": "More", "text": "# More\n\nSomething else entirely."}
    api.post("/ingest", json={"documents": [extra]}, headers={"X-Admin-Key": "secret"})
    assert len(api.get("/map").json()) == len(before) + 1


def test_map_of_an_empty_library(services):
    with TestClient(create_app(services)) as api:
        assert api.get("/map").json() == []


def test_saved_index_restores_the_same_search(api, services, tmp_path):
    s, qdrant = services.settings, services.qdrant
    path = tmp_path / "points.jsonl"
    vector = services.llm.embed([Q["question"]], "RETRIEVAL_QUERY")[0]

    def search():
        return [(h.chunk_id, round(h.score, 5), h.text) for h in
                hybrid_search(qdrant, s, vector, encode_query(Q["question"]), None, 5)]
    before, meta, n = search(), get_meta(qdrant, s), count_points(qdrant, s)
    assert save_index(qdrant, s, path) == n
    assert load_index(qdrant, s, path) == 0          # never touches an index that has chunks

    delete_stale(qdrant, s, ["keys"], keep=[])
    set_meta(qdrant, s, avgdl=1.0)
    assert count_points(qdrant, s) == 0
    s.load_index = str(path)
    with TestClient(create_app(services)):           # loaded at startup
        assert (search(), get_meta(qdrant, s), count_points(qdrant, s)) == (before, meta, n)


def test_index_made_with_another_model_is_refused(api, services, tmp_path):
    s, qdrant = services.settings, services.qdrant
    save_index(qdrant, s, tmp_path / "p.jsonl")
    delete_stale(qdrant, s, ["keys"], keep=[])
    s.embed_model = "other"
    with pytest.raises(ValueError, match="other"):
        load_index(qdrant, s, tmp_path / "p.jsonl")
