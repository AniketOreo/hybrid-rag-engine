"""The examples/ scripts: documents they build are valid, and the agent loop uses the tool."""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import agent_tool  # noqa: E402
import search_then_your_llm  # noqa: E402
import sync_docs  # noqa: E402


@pytest.fixture
def docs_folder(tmp_path):
    (tmp_path / "billing").mkdir()
    (tmp_path / "billing" / "Refunds.md").write_text(
        "# Refunds\n\n## Who can get one\n\nAnyone within 30 days.", encoding="utf-8")
    (tmp_path / "faq.txt").write_text("Plain text answers.", encoding="utf-8")
    (tmp_path / "pinned.md").write_text(
        "---\ndoc_id: pinned\ntitle: Pinned title\ncategory: misc\n---\n# Other\n\nBody", encoding="utf-8")
    (tmp_path / "empty.md").write_text("---\ntitle: x\n---\n", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    return tmp_path


def test_sync_builds_valid_documents(docs_folder):
    docs = sync_docs.collect(docs_folder)
    assert [(d["doc_id"], d["title"], d["category"], d["source"]) for d in docs] == [
        ("billing-refunds", "Refunds", "billing", "billing/Refunds.md"),
        ("faq", "faq", "docs", "faq.txt"),
        ("pinned", "Pinned title", "misc", "pinned.md"),
    ]
    assert docs[2]["text"].startswith("# Other")             # front matter is not sent as text
    for d in docs:
        Document(**d)                                        # the engine will accept them


def test_synced_documents_can_be_ingested(services, docs_folder):
    with TestClient(create_app(services)) as client:
        r = client.post("/ingest", json={"documents": sync_docs.collect(docs_folder)})
        assert r.status_code == 200 and r.json()["documents"] == 3


def test_agent_searches_then_answers(monkeypatch):
    replies = iter([
        {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "search_docs", "arguments": json.dumps({"query": "refund window"})}}]},
        {"content": "Within 30 days (Refunds › Who can get one)."},
    ])
    sent = []
    monkeypatch.setattr(agent_tool, "chat", lambda messages, **kw: (sent.append(list(messages)), next(replies))[1])
    monkeypatch.setattr(agent_tool, "search", lambda q, url, ws: [
        {"heading_path": ["Refunds", "Who can get one"], "title": "Refunds", "text": "Anyone within 30 days."}])
    assert agent_tool.run("Can I get a refund?") == "Within 30 days (Refunds › Who can get one)."
    tool_reply = sent[1][-1]
    assert tool_reply["role"] == "tool" and tool_reply["tool_call_id"] == "c1"
    assert 'section="Refunds › Who can get one"' in tool_reply["content"]


def test_agent_gives_up_after_too_many_searches(monkeypatch):
    call = {"content": None, "tool_calls": [{"id": "c", "type": "function", "function": {
        "name": "search_docs", "arguments": '{"query": "x"}'}}]}
    monkeypatch.setattr(agent_tool, "chat", lambda messages, **kw: call)
    monkeypatch.setattr(agent_tool, "search", lambda q, url, ws: [])
    assert agent_tool.run("?", max_steps=2).startswith("Stopped")


def test_sources_are_numbered_for_any_llm():
    text = search_then_your_llm.format_sources([
        {"heading_path": [], "title": "Intro", "text": "a"},
        {"heading_path": ["Keys", "Rotation"], "title": "Keys", "text": "b"}])
    assert '<source id="1" section="Intro">' in text and '<source id="2" section="Keys › Rotation">' in text
