"""Offline stand-ins for Gemini, so tests never call the network."""
import re
import zlib

import numpy as np

TOKEN = re.compile(r"[a-z0-9_]+")


class FakeLLM:
    """Hashed bag-of-words embeddings: texts that share words get similar vectors.

    A small bias on every dimension keeps vectors non-zero for empty text.
    """

    def __init__(self, dim: int = 768, reply: str = "This is the answer [1]."):
        self.dim = dim
        self.reply = reply
        self.generate_calls: list[tuple[str, str]] = []
        self.conflicts: list = []           # what find_conflicts returns
        self.conflict_calls = 0
        self.embed_calls: list[tuple[int, str]] = []

    def embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        self.embed_calls.append((len(texts), task_type))
        out = []
        for text in texts:
            v = np.full(self.dim, 0.01, dtype=np.float32)
            for tok in TOKEN.findall(text.lower()):
                v[zlib.crc32(tok.encode()) % self.dim] += 1.0
            out.append((v / np.linalg.norm(v)).tolist())
        return out

    def generate(self, question: str, context: str) -> str:
        self.generate_calls.append((question, context))
        return self.reply

    def find_conflicts(self, question: str, context: str) -> list:
        self.conflict_calls += 1
        return self.conflicts


class FakeReranker:
    """Scores a passage by how many of the question's keywords it contains."""

    model_name = "fake-reranker"

    def __init__(self):
        self.calls = 0

    def rerank(self, query, hits, top_n=5):
        from app.rerank import apply_scores, passage_text
        from app.sparse import tokenize

        self.calls += 1
        terms = set(tokenize(query))
        scores = {h.chunk_id: float(len(terms & set(tokenize(passage_text(h))))) for h in hits}
        return apply_scores(hits, scores, top_n)
