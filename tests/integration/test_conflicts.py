"""check_conflicts: sources that disagree, e.g. an old and a new attendance rule."""
import pytest
from fastapi.testclient import TestClient

from app.conflicts import FoundConflict, FoundSide, verified
from app.errors import DailyLimitReached, UpstreamBusy
from app.main import create_app
from app.prompts import DONT_KNOW
from app.schemas import Hit

QUESTION = "What attendance do I need for the exam?"
OLD = {"doc_id": "notice-2024", "category": "rules", "title": "Notice 2024",
       "text": "# Notice 2024\n\nStudents need **75%** attendance\nto sit the exam."}
NEW = {"doc_id": "notice-2026", "category": "rules", "title": "Notice 2026",
       "text": "# Notice 2026\n\nStudents need 80% attendance to sit the exam."}
OLD_SAYS = "Students need 75% attendance to sit the exam."
NEW_SAYS = "Students need 80% attendance to sit the exam."


def hit(n: int, doc: dict) -> Hit:
    return Hit(chunk_id=f"{doc['doc_id']}::0", source=f"{doc['doc_id']}.md", heading_path=[doc["title"]],
               score=1.0, rank=n, **{k: doc[k] for k in ("doc_id", "category", "title", "text")})


def found(first=(1, OLD_SAYS, "75%"), second=(2, NEW_SAYS, "80%"), same=True,
          replaces=False) -> FoundConflict:
    sides = [FoundSide(source=n, quote=q, applies_to="all students", value=v) for n, q, v in (first, second)]
    return FoundConflict(topic="Attendance", first=sides[0], second=sides[1],
                         same_thing=same, replaces=replaces)


HITS = [hit(1, OLD), hit(2, NEW), hit(3, {**OLD, "text": "Students need 70% attendance for sports."})]


def test_a_real_disagreement_is_kept_with_both_quotes():
    (c,) = verified([found()], HITS)          # the first quote lost its ** and its line break
    assert c.topic == "Attendance"
    assert [(s.n, s.doc_id, s.value) for s in c.sides] == [(1, "notice-2024", "75%"),
                                                           (2, "notice-2026", "80%")]
    assert c.sides[1].quote == NEW_SAYS and c.sides[1].section == "Notice 2026"


@pytest.mark.parametrize("bad", [
    found(second=(2, "Students need 90% attendance.", "90%")),                      # invented quote
    found(second=(9, NEW_SAYS, "80%")),                                             # no such source
    found(second=(3, "Students need 70% attendance for sports.", "70%")),           # the same document
    found(second=(2, NEW_SAYS, "85%")),                                             # number not in the quote
    found(second=(2, "", "80%")),
    found(same=False),                                                              # e.g. two companies
    found(replaces=True),                                                           # "extended to ..."
    found(first=(1, "to sit the exam.", "Needed"), second=(2, "attendance to sit the exam.", "needed")),
])
def test_what_cannot_be_shown_is_dropped(bad):
    assert verified([bad], HITS) == []


def test_an_amount_may_lose_its_comma():
    fees = [hit(n, {**OLD, "doc_id": f"fee-{n}", "text": f"The fee is {fee}."})
            for n, fee in ((1, "42,000"), (2, "45,500"))]
    pair = found((1, "The fee is 42,000.", "42000"), (2, "The fee is 45,500.", "45,500"))
    assert len(verified([pair], fees)) == 1


def test_the_same_disagreement_is_reported_once():
    swapped = found(first=(2, NEW_SAYS, "80%"), second=(1, OLD_SAYS, "75%"))
    assert len(verified([found(), swapped], HITS)) == 1


@pytest.fixture
def api(services):
    services.settings.public_demo = False
    with TestClient(create_app(services)) as client:
        assert client.post("/ingest", json={"documents": [OLD, NEW]}).status_code == 200
        yield client


def ask(api, **body):
    r = api.post("/query", json={"question": QUESTION, **body})
    assert r.status_code == 200, r.text
    return r.json()


def in_source_order(services, api) -> list[FoundConflict]:
    """Source numbers depend on the ranking, so look up which notice came first."""
    final = api.post("/search", json={"question": QUESTION}).json()["final"]
    n = {h["doc_id"]: i for i, h in enumerate(final, start=1)}
    return [found((n["notice-2024"], OLD_SAYS, "75%"), (n["notice-2026"], NEW_SAYS, "80%"))]


def test_nothing_changes_unless_asked(api, services):
    body = ask(api)
    assert body["conflicts"] == [] and "conflicts" not in body["latency_ms"]
    assert services.llm.conflict_calls == 0


def test_conflicts_are_returned_and_cached_apart_from_plain_answers(api, services):
    services.llm.conflicts = in_source_order(services, api)
    ask(api)                                                     # a plain answer is cached first
    body = ask(api, check_conflicts=True)
    assert body["cache_hit"] is False and body["latency_ms"]["conflicts"] >= 0
    assert [s["value"] for s in body["conflicts"][0]["sides"]] == ["75%", "80%"]
    again = ask(api, check_conflicts=True)
    assert again["cache_hit"] is True and again["conflicts"] == body["conflicts"]
    plain = ask(api)
    assert plain["cache_hit"] is True and plain["conflicts"] == []
    assert services.llm.conflict_calls == 1


@pytest.mark.parametrize("error", [UpstreamBusy("busy"), DailyLimitReached("used up")])
def test_a_failed_check_keeps_the_answer_and_is_tried_again(api, services, monkeypatch, error):
    def fail(question, context):
        raise error
    monkeypatch.setattr(services.llm, "find_conflicts", fail)
    body = ask(api, check_conflicts=True)
    assert body["answerable"] is True and body["conflicts"] == []
    assert any("could not be checked" in n for n in body["notes"])
    assert ask(api, check_conflicts=True)["cache_hit"] is False


def test_a_conflict_can_be_why_there_is_no_answer(api, services):
    services.llm.conflicts, services.llm.reply = in_source_order(services, api), DONT_KNOW
    body = ask(api, check_conflicts=True)
    assert body["answerable"] is False and len(body["conflicts"]) == 1


def test_no_check_without_a_second_document(api, services):
    ask(api, check_conflicts=True, filters={"doc_id": "notice-2026"})
    assert services.llm.conflict_calls == 0
