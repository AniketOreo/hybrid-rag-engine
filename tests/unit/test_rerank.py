"""Phase 5: reranker ordering logic, with the FlashRank model replaced by a stub."""
from app.rerank import FlashRankReranker, apply_scores, passage_text
from app.schemas import Hit
from tests.fakes import FakeReranker


def hit(i, text, heading="Section"):
    return Hit(chunk_id=f"c{i}", doc_id="d", source="s", category="api", title="Doc",
               heading_path=["Doc", heading], text=text, score=1.0 / i, rank=i)


HITS = [hit(1, "invoices are generated monthly"), hit(2, "billing plans and prices"),
        hit(3, "reset your account password in settings"), hit(4, "password rules"),
        hit(5, "webhooks"), hit(6, "regions")]


def test_apply_scores_orders_and_records_previous_rank():
    out = apply_scores(HITS, {"c1": 0.1, "c2": 0.2, "c3": 0.9, "c4": 0.5, "c5": 0.0,
                              "c6": 0.3}, top_n=3)
    assert [h.chunk_id for h in out] == ["c3", "c4", "c6"]
    assert [h.rank for h in out] == [1, 2, 3]
    assert [h.prev_rank for h in out] == [3, 4, 6]
    assert [h.rerank_score for h in out] == [0.9, 0.5, 0.3]
    assert out[0].score == HITS[2].score          # the retrieval score is kept alongside


def test_fake_reranker_returns_exactly_top_n():
    out = FakeReranker().rerank("reset my password", HITS, top_n=5)
    assert len(out) == 5 and out[0].chunk_id == "c3"
    assert all(a.rerank_score >= b.rerank_score for a, b in zip(out, out[1:]))
    assert FakeReranker().rerank("x", HITS[:2], top_n=5) and \
        len(FakeReranker().rerank("x", HITS[:2], top_n=5)) == 2


class StubRanker:
    def __init__(self):
        self.requests = []

    def rerank(self, request):
        self.requests.append(request)
        # pretend the model prefers longer passages
        return sorted(({"id": p["id"], "text": p["text"], "score": len(p["text"]) / 100}
                       for p in request.passages), key=lambda r: r["score"], reverse=True)


def test_flashrank_wrapper_maps_results_back_to_hits():
    stub = StubRanker()
    reranker = FlashRankReranker("stub-model", ranker=stub)
    out = reranker.rerank("reset my password", HITS, top_n=2)
    assert [h.chunk_id for h in out] == ["c3", "c1"]
    # one (question, passage) pair per model call: no padding, scores independent of batchmates
    assert [len(r.passages) for r in stub.requests] == [1] * len(HITS)
    first = stub.requests[0].passages[0]["text"]
    assert first == passage_text(HITS[0]) == "Doc › Section\n\ninvoices are generated monthly"
    assert stub.requests[0].query == "reset my password"


def test_flashrank_wrapper_skips_model_for_no_hits():
    stub = StubRanker()
    assert FlashRankReranker("stub-model", ranker=stub).rerank("q", [], 5) == []
    assert stub.requests == []
