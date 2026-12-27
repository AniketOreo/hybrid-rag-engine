"""Temporary workspaces: a visitor's own documents, kept apart from the main library."""
import time

import pytest
from fastapi.testclient import TestClient

from app import demo
from app.errors import BadRequest, UpstreamBusy
from app.main import create_app
from app.schemas import UploadedFile
from app.workspaces import settings_for, slug, to_documents

MAIN = {"doc_id": "keys", "category": "auth", "title": "Keys",
        "text": "# Keys\n\n## Rotation\n\nRotate a key in settings. Rotation keeps the old key for a day."}
REFUNDS = {"name": "Refund Policy.md",
           "text": "# Refund policy\n\n## Who can get a refund\n\n" + "Customers get a refund within 30 days "
                   "of purchase, as long as the order was not a custom build. " * 4 + "\n\n## How refunds are "
                   "paid\n\n" + "Refunds go back to the original card within five working days. " * 4}
ADMIN = {"X-Admin-Key": "secret"}


@pytest.fixture
def api(services):
    s = services.settings
    s.public_demo, s.admin_key, s.workspaces_enabled = True, "secret", True
    s.workspace_uploads_per_minute = 0
    with TestClient(create_app(services)) as client:
        assert client.post("/ingest", json={"documents": [MAIN]}, headers=ADMIN).status_code == 200
        yield client
        spaces = client.app.state.workspaces
        for workspace_id in spaces.ids():           # a real Qdrant server keeps collections
            spaces.drop(workspace_id)


def make(api, *files):
    r = api.post("/workspaces", json={"files": list(files) or [REFUNDS]})
    assert r.status_code == 201, r.text
    return r.json()


def ask(api, path="/search", **body):
    return api.post(path, json={"question": "How do refunds work?", **body})


def sources(r) -> set[str]:
    return {h["doc_id"] for h in r.json()["final"]}


# ---------------------------------------------------------------- turning files into documents

def test_titles_come_from_front_matter_then_heading_then_file_name():
    docs = to_documents([
        UploadedFile(name="a.md", text="---\ntitle: From front matter\ncategory: billing\n---\n# Heading\n\nText"),
        UploadedFile(name="b.md", text="Intro\n\n# From the heading\n\nText"),
        UploadedFile(name="notes v2.txt", text="Just plain text, no headings."),
        UploadedFile(name="pasted-text.md", text="Shipping\n\nParcels take 3 days."),
    ], max_files=5, max_bytes=10_000)
    assert [d.title for d in docs] == ["From front matter", "From the heading", "notes v2", "Shipping"]
    assert [d.category for d in docs] == ["billing", "uploaded", "uploaded", "uploaded"]
    assert docs[0].text.startswith("# Heading")             # the front matter is not searched
    assert docs[2].source == "upload:notes v2.txt"


def test_document_ids_are_valid_and_unique():
    assert slug("Refund Policy (v2).md") == "refund-policy-v2"
    assert slug("C:\\Users\\me\\faq.markdown") == "c-users-me-faq"
    docs = to_documents([UploadedFile(name=n, text="text") for n in ("FAQ.md", "faq.txt", "!!!.md")],
                        max_files=5, max_bytes=10_000)
    assert [d.doc_id for d in docs] == ["faq", "faq-2", "document-3"]
    assert docs[0].source == "upload:FAQ.md"


def test_folder_paths_in_file_names_are_dropped():
    doc, = to_documents([UploadedFile(name="../../etc/notes.txt", text="x")], 5, 10_000)
    assert doc.source == "upload:notes.txt"


@pytest.mark.parametrize("files, problem", [
    ([UploadedFile(name="a.pdf", text="x")], "only Markdown"),
    ([UploadedFile(name="a.md", text="  \n")], "is empty"),
    ([UploadedFile(name=f"{i}.md", text="x") for i in range(6)], "at most 5 files"),
    ([UploadedFile(name="a.md", text="é" * 6_000)], "the limit is 10 KB"),    # é is 2 bytes
])
def test_bad_uploads_are_refused_with_a_reason(files, problem):
    with pytest.raises(BadRequest, match=problem):
        to_documents(files, max_files=5, max_bytes=10_000)


# ---------------------------------------------------------------- the API

def test_a_workspace_is_searched_on_its_own(api):
    info = make(api)
    assert info["documents"] == [{"doc_id": "refund-policy", "title": "Refund policy",
                                  "source": "upload:Refund Policy.md", "chunks": 2}]
    assert info["chunks"] == 2 and len(info["workspace_id"]) == 16
    assert sources(ask(api, workspace=info["workspace_id"])) == {"refund-policy"}
    assert sources(ask(api)) == {"keys"}                     # the main library is untouched
    assert api.get("/health").json()["points"] == 1


def test_answers_cite_the_uploaded_documents(api, fake_llm):
    workspace = make(api)["workspace_id"]
    r = ask(api, "/query", workspace=workspace).json()
    assert r["answerable"] and r["citations"][0]["source"] == "upload:Refund Policy.md"
    again = ask(api, "/query", workspace=workspace).json()
    assert again["cache_hit"]
    assert not ask(api, "/query").json()["cache_hit"]       # each workspace has its own cache


def test_workspaces_cannot_see_each_other(api):
    first = make(api)["workspace_id"]
    second = make(api, {"name": "shipping.md", "text": "# Shipping\n\nParcels arrive in 3 days."})["workspace_id"]
    assert sources(ask(api, workspace=first)) == {"refund-policy"}
    assert sources(ask(api, workspace=second)) == {"shipping"}


def test_workspace_map_shows_only_its_sections(api):
    workspace = make(api)["workspace_id"]
    points = api.get(f"/map?workspace={workspace}").json()
    assert {p["doc_id"] for p in points} == {"refund-policy"} and len(points) == 2
    assert {p["doc_id"] for p in api.get("/map").json()} == {"keys"}


def test_info_and_delete(api):
    workspace = make(api)["workspace_id"]
    info = api.get(f"/workspaces/{workspace}").json()
    assert info["workspace_id"] == workspace and info["expires_at"].endswith("+00:00")
    assert api.delete(f"/workspaces/{workspace}").status_code == 204
    assert api.get(f"/workspaces/{workspace}").status_code == 404
    assert ask(api, workspace=workspace).status_code == 404
    assert api.app.state.workspaces.ids() == []


def test_expired_workspaces_are_deleted(api):
    spaces = api.app.state.workspaces
    old = make(api)["workspace_id"]
    spaces.clock = lambda: time.time() + 61 * 60
    r = ask(api, workspace=old)
    assert r.status_code == 404 and "expired" in r.json()["detail"]
    assert old not in spaces.ids()
    new = make(api)["workspace_id"]                          # making one sweeps the rest
    assert spaces.ids() == [new]


def test_expired_workspaces_are_swept_when_a_new_one_is_made(api):
    spaces = api.app.state.workspaces
    old = make(api)["workspace_id"]
    spaces.clock = lambda: time.time() + 61 * 60
    new = make(api)["workspace_id"]
    assert spaces.ids() == [new] and old != new


def test_unknown_or_malformed_workspace(api):
    assert ask(api, workspace="0123456789abcdef").status_code == 404
    assert ask(api, workspace="../../etc").status_code == 422
    assert api.get("/workspaces/not-an-id").status_code == 404


def test_off_unless_enabled(api):
    api.app.state.services.settings.workspaces_enabled = False
    assert api.get("/health").json()["workspaces"] is None
    r = api.post("/workspaces", json={"files": [REFUNDS]})
    assert r.status_code == 404 and "switched off" in r.json()["detail"]


def test_health_lists_the_limits(api):
    limits = api.get("/health").json()["workspaces"]
    assert limits == {"max_files": 5, "max_bytes": 100_000, "ttl_minutes": 60,
                      "suffixes": [".md", ".markdown", ".txt"]}


def test_too_many_workspaces_at_once(api):
    api.app.state.services.settings.workspace_max_active = 1
    make(api)
    r = api.post("/workspaces", json={"files": [REFUNDS]})
    assert r.status_code == 503 and r.headers["Retry-After"] == "300"


def test_daily_limit(api):
    api.app.state.workspaces.daily.per_day = 1
    make(api)
    r = api.post("/workspaces", json={"files": [REFUNDS]})
    assert r.status_code == 503 and "workspaces are used up" in r.json()["detail"]


def test_uploads_have_their_own_rate_limit(services):
    services.settings.workspaces_enabled = True
    services.settings.workspace_uploads_per_minute = 1
    with TestClient(create_app(services)) as client:
        assert client.post("/workspaces", json={"files": [REFUNDS]}).status_code == 201
        r = client.post("/workspaces", json={"files": [REFUNDS]})
        assert r.status_code == 429 and "uploads" in r.json()["detail"]
        assert client.post("/search", json={"question": "refunds"}).status_code == 200
        for workspace_id in client.app.state.workspaces.ids():
            client.app.state.workspaces.drop(workspace_id)


def test_oversized_body_is_refused_before_parsing(api):
    api.app.state.services.settings.workspace_max_bytes = 1_000
    r = api.post("/workspaces", content=b'{"files": [' + b" " * 40_000 + b"]}",
                 headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and "too large" in r.json()["detail"]


def test_too_many_sections(api):
    api.app.state.services.settings.workspace_max_chunks = 1
    r = api.post("/workspaces", json={"files": [REFUNDS]})
    assert r.status_code == 400 and "2 sections; the limit is 1" in r.json()["detail"]
    assert api.app.state.workspaces.ids() == []


def test_invalid_json_is_explained(api):
    r = api.post("/workspaces", json={"files": []})
    assert r.status_code == 400 and r.json()["detail"].startswith("files:")
    r = api.post("/workspaces", content=b"not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_a_failed_upload_leaves_nothing_behind(api, fake_llm, monkeypatch):
    monkeypatch.setattr(fake_llm, "embed", lambda *a: (_ for _ in ()).throw(UpstreamBusy("busy")))
    r = api.post("/workspaces", json={"files": [REFUNDS]})
    assert r.status_code == 503
    assert api.app.state.workspaces.ids() == []


def test_saved_answers_are_only_for_the_main_library(api, fake_llm, monkeypatch):
    workspace = make(api)["workspace_id"]
    question = "How do refunds work?"
    response = {"answer": "Saved [1].", "citations": [], "answerable": True, "mode": "hybrid",
                "latency_ms": {"total": 5.0}}
    monkeypatch.setattr(demo, "load_examples", lambda: [
        {"question": question.lower(), "saved_at": "2026-12-04", "response": response}])
    monkeypatch.setattr(fake_llm, "generate", lambda *a: (_ for _ in ()).throw(UpstreamBusy("busy")))
    assert ask(api, "/query", use_cache=False).json()["saved_at"] == "2026-12-04"
    assert ask(api, "/query", workspace=workspace, use_cache=False).status_code == 503


def test_collection_names_stay_inside_the_main_prefix(settings):
    ws = settings_for(settings, "0123456789abcdef")
    assert ws.collection.startswith(settings.collection + "__ws_0123456789abcdef_")
    assert len({ws.collection, ws.meta_collection, ws.cache_collection}) == 3
    assert settings.collection == settings_for(settings, "0123456789abcdef").collection[:len(settings.collection)]
