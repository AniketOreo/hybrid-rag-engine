"""BM25 sparse vectors.

BM25 score of term t in chunk d:

    IDF(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))

We store the tf part (everything except IDF) for each chunk. Qdrant multiplies in IDF at
query time, because the collection uses Modifier.IDF, so adding documents updates every
word's rarity without re-encoding old chunks. A query vector has weight 1.0 per unique term.
"""
from __future__ import annotations

import re
import zlib
from collections import Counter, defaultdict

from qdrant_client import models

K1 = 1.2    # how fast repeated words stop adding score
B = 0.75    # how much long chunks are penalised relative to the average length

# Keeps identifiers whole: err_quota_429, retry-after, v2.3, api.orbitly.example
TOKEN = re.compile(r"[a-z0-9]+(?:[_\-.][a-z0-9]+)*")
JOINER = re.compile(r"[_\-.]")
STOPWORDS = frozenset("""
a an and are as at be but by can could do does did for from has have how i if in into is it
its me my of on or our so than that the their them then there these they this those to was
we were what when where which while who why will with would you your
""".split())


def _plural(word: str) -> str:
    """Light plural folding (retries -> retry, limits -> limit) for plain words only."""
    if len(word) <= 3 or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase words, stopwords removed. A joined identifier is kept whole and its parts
    are emitted too, so 'ERR_QUOTA_429' matches both 'err_quota_429' and 'quota'."""
    out: list[str] = []
    for tok in TOKEN.findall(text.lower()):
        if JOINER.search(tok):
            out.append(tok)
            out.extend(_plural(p) for p in JOINER.split(tok) if p and p not in STOPWORDS)
        elif tok not in STOPWORDS:
            out.append(_plural(tok))
    return out


def term_index(term: str) -> int:
    """Stable across processes and machines. Never use hash(): it is randomised per run."""
    return zlib.crc32(term.encode("utf-8")) & 0x7FFFFFFF


def doc_length(text: str) -> int:
    return len(tokenize(text))


def _sparse(weights: dict[int, float]) -> models.SparseVector:
    indices = sorted(weights)
    return models.SparseVector(indices=indices, values=[weights[i] for i in indices])


def encode_document(text: str, avgdl: float, k1: float = K1, b: float = B) -> models.SparseVector:
    tokens = tokenize(text)
    dl = max(len(tokens), 1)
    avgdl = avgdl if avgdl > 0 else dl
    weights: dict[int, float] = defaultdict(float)   # merges the rare hash collision
    for term, tf in Counter(tokens).items():
        weights[term_index(term)] += tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
    return _sparse(weights)


def encode_query(text: str) -> models.SparseVector:
    return _sparse({term_index(t): 1.0 for t in set(tokenize(text))})
