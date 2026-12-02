"""Offline stand-ins for Gemini, so tests never call the network."""
import re
import zlib

import numpy as np

TOKEN = re.compile(r"[a-z0-9_]+")


class FakeLLM:
    """Hashed bag-of-words embeddings: texts that share words get similar vectors.

    A small bias on every dimension keeps vectors non-zero for empty text.
    """

    def __init__(self, dim: int = 768):
        self.dim = dim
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
