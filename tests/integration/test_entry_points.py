"""Phase 10: the ways the project is really started: server, ingest command, eval command."""
import json
import logging
import socket

import pytest
from fastapi.testclient import TestClient

from app import ingest, main, services as services_module
from app.config import Settings
from app.errors import NotConfigured
from app.services import Services, build_services
from app.store import count_points, ensure_collections, make_client
from eval import llm_cache, run_eval
from tests.fakes import FakeLLM, FakeReranker


def test_offline_tests_cannot_reach_the_internet():
    with pytest.raises(AssertionError, match="offline test"):
        socket.create_connection(("192.0.2.1", 443), timeout=1)


def test_server_builds_its_services_once_and_closes_qdrant(services, monkeypatch):
    built, closed = [], []
    monkeypatch.setattr(main, "build_services", lambda: built.append(1) or services)
    monkeypatch.setattr(services.qdrant._client, "close", lambda: closed.append(1))
    logger = logging.getLogger("app")
    before = logger.handlers[:], logger.level, logger.propagate
    try:
        with TestClient(main.create_app()) as api:
            assert [api.get("/health").status_code for _ in range(2)] == [200, 200]
            assert not closed
            main.setup_logging()
            assert len(logger.handlers) == 1          # no doubled log lines
        assert (built, closed) == ([1], [1])
    finally:
        logger.handlers[:], logger.level, logger.propagate = before


def test_build_services_loads_the_configured_reranker(settings, monkeypatch):
    monkeypatch.setattr(services_module, "FlashRankReranker", lambda *args: args)
    assert build_services(settings).reranker[0] == settings.reranker_model
    assert build_services(settings, load_reranker=False).reranker is None


def test_ingest_command_saves_an_index_that_can_be_reopened(tmp_path, monkeypatch, capsys):
    settings = Settings(_env_file=None, qdrant_path=str(tmp_path / "index"))
    monkeypatch.setattr(ingest, "get_settings", lambda: settings)
    monkeypatch.setattr("app.llm.GeminiClient", lambda s: FakeLLM())
    assert ingest.main(["data/kb", "--qdrant-mode", "local"]) == 0
    assert "Ingested 10 documents as 55 chunks" in capsys.readouterr().out

    local = settings.model_copy(update={"qdrant_mode": "local"})
    client = make_client(local)
    try:
        assert count_points(client, local) == 55
    finally:
        client.close()


@pytest.mark.parametrize("text, problem", [
    ("# No front matter", "missing front matter"),
    ("---\ndoc_id: a\ntitle: T\n---\n\nText", "missing category"),
])
def test_bad_documents_are_named_in_the_error(tmp_path, text, problem):
    (tmp_path / "bad.md").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=f"bad.md: .*{problem}"):
        ingest.load_folder(tmp_path)


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no .md files"):
        ingest.load_folder(tmp_path)


def test_qdrant_server_gets_an_index_for_every_filter_field(settings, qdrant, monkeypatch):
    settings.qdrant_mode = "server"
    indexed = []
    monkeypatch.setattr(qdrant._client, "create_payload_index",
                        lambda collection, field_name, **kw: indexed.append((collection, field_name)))
    ensure_collections(qdrant, settings)
    assert indexed == [(settings.collection, f) for f in ("doc_id", "category", "source")] + [
        (settings.cache_collection, "key")]


@pytest.fixture
def eval_command(services, tmp_path, monkeypatch):
    def no_key(settings, prompt):
        raise NotConfigured("GROQ_API_KEY is not set")

    fake = services.llm
    fake.s = services.settings
    real_cache = llm_cache.CachedLLM
    monkeypatch.setattr(llm_cache, "ask_judge", no_key)
    monkeypatch.setattr(run_eval, "Settings", lambda **kw: services.settings)
    monkeypatch.setattr(run_eval, "GeminiClient", lambda s: fake)
    monkeypatch.setattr(run_eval, "CachedLLM", lambda g, path: real_cache(g, tmp_path / "cache"))
    monkeypatch.setattr(run_eval, "build_services", lambda s, load_reranker: Services(
        s, services.qdrant, fake, FakeReranker() if load_reranker else None))

    def run(*args):
        code = run_eval.main([*args, "--repeats", "1", "--reports", str(tmp_path)])
        return code, json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    level = logging.getLogger("app").level
    yield run
    logging.getLogger("app").setLevel(level)          # the command silences the app's logs


def test_eval_command_without_a_judge_key_still_reports_the_rest(eval_command, capsys):
    code, report = eval_command("--modes", "dense,hybrid_rerank")
    assert code == 0 and "GROQ_API_KEY" in capsys.readouterr().out
    assert set(report["summary"]) == {"dense", "hybrid_rerank"}
    assert report["summary"]["dense"]["faithfulness"] is None


def test_eval_command_retrieval_only(eval_command):
    _, report = eval_command("--modes", "hybrid", "--retrieval-only")
    assert "faithfulness" not in report["summary"]["hybrid"]
    assert len(report["rows"]) == 15


def test_eval_command_rejects_unknown_modes(eval_command):
    with pytest.raises(SystemExit):
        eval_command("--modes", "magic")
