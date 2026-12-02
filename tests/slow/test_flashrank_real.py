"""Real FlashRank model (downloaded once into ./models). Run with:  pytest -m slow"""
from pathlib import Path

import pytest

from app.config import Settings
from app.ingest import ingest_documents, load_folder
from app.rerank import FlashRankReranker
from app.retrieval import retrieve
from app.schemas import Hit
from app.services import Services

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def reranker():
    s = Settings(_env_file=None)
    return FlashRankReranker(s.reranker_model, s.reranker_cache_dir, s.reranker_max_length)


def make_hit(i, text):
    return Hit(chunk_id=f"c{i}", doc_id="d", source="s", category="c", title="T",
               heading_path=["T"], text=text, score=0.0, rank=i)


def test_password_passage_beats_billing_passage(reranker):
    hits = [make_hit(1, "How invoices are generated each month"),
            make_hit(2, "Steps to reset your account password")]
    out = reranker.rerank("reset my password", hits, top_n=2)
    assert out[0].chunk_id == "c2" and out[0].prev_rank == 2


def test_real_reranker_on_knowledge_base(settings, qdrant, fake_llm, reranker):
    # not an eval question: tests must not tune the system towards the frozen exam
    services = Services(settings=settings, qdrant=qdrant, llm=fake_llm, reranker=reranker)
    ingest_documents(load_folder(Path("data/kb")), qdrant=qdrant, embedder=fake_llm,
                     settings=settings)
    result = retrieve("How many times is a failed webhook delivery retried?", "hybrid_rerank",
                      services=services)
    assert result.final[0].heading_path[-1] == "Delivery and retries"
