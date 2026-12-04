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


def test_live_answers_are_cited_and_unanswerable_questions_declined(gemini):
    from app.prompts import is_dont_know

    context = ('<source id="1" doc="a.md" section="Keys">\n'
               "Old keys keep working for 24 hours after rotation.\n</source>")
    answer = gemini.generate("How long do old keys work after rotation?", context)
    assert "24" in answer and "[1]" in answer
    assert is_dont_know(gemini.generate("What colour is the logo?", context))


def test_live_judge_catches_a_wrong_number():
    s = Settings()
    if not s.groq_api_key:
        pytest.skip("GROQ_API_KEY not set")
    from eval.judge import JudgeResult, ask_judge, build_judge_prompt, faithfulness

    source = ('<source id="1" doc="a.md" section="Keys">\nOld keys keep working for 24 hours '
              "after rotation. Rotation needs the admin scope.\n</source>")
    question = "How long do old keys work, and which scope does rotation need?"

    def score(answer):
        return faithfulness(JudgeResult(**ask_judge(
            s, build_judge_prompt(question, source, answer))))

    assert score("Old keys work for 24 hours [1]. Rotation needs the admin scope [1].") == 1
    assert score("Old keys work for 48 hours [1]. Rotation needs the admin scope [1].") == 0.5
