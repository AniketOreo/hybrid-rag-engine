"""Live checks against the real Gemini API. Run with:  pytest -m live"""
import numpy as np
import pytest

from app.config import Settings
from app.llm import GeminiClient

pytestmark = pytest.mark.live


@pytest.fixture
def gemini():
    s = Settings()
    if not s.gemini_api_key:
        pytest.skip("GEMINI_API_KEY not set")
    return GeminiClient(s)


def test_live_embeddings_are_768_dim_unit_vectors(gemini):
    docs = gemini.embed(["Orbitly returns ERR_QUOTA_429 when the quota is exceeded.",
                         "Invoices are issued on the first day of each month."],
                        "RETRIEVAL_DOCUMENT")
    query = gemini.embed(["What happens when I send too many requests?"], "RETRIEVAL_QUERY")[0]
    assert all(len(v) == 768 and np.isclose(np.linalg.norm(v), 1.0, atol=1e-4) for v in docs)
    scores = [float(np.dot(query, d)) for d in docs]
    assert scores[0] > scores[1]          # the rate-limit sentence is the better match
