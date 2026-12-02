"""Phase 3: BM25 tokenizer and sparse encoder."""
import os
import subprocess
import sys

from app.sparse import encode_document, encode_query, term_index, tokenize


def weight(vec, term):
    return dict(zip(vec.indices, vec.values)).get(term_index(term), 0.0)


def test_identifiers_kept_whole_and_split_into_parts():
    tokens = tokenize("Orbitly returns ERR_QUOTA_429 with a Retry-After header in v2.3.")
    for t in ("err_quota_429", "err", "quota", "429", "retry-after", "retry", "after",
              "v2.3", "header", "orbitly"):
        assert t in tokens
    assert "v2.3." not in tokens                   # sentence-ending dot is not part of it


def test_stopwords_dropped_and_plurals_folded():
    tokens = tokenize("What are the limits for retries of the webhooks?")
    assert tokens == ["limit", "retry", "webhook"]
    assert tokenize("status access analysis") == ["status", "access", "analysis"]


def test_setting_names_survive():
    assert "max_inflight_requests" in tokenize("Set max_inflight_requests=8")
    assert "orb_live" in tokenize("Keys start with `orb_live_`")


def test_term_index_is_stable_across_processes():
    code = "from app.sparse import term_index; print(term_index('err_quota_429'))"
    outputs = set()
    for seed in ("1", "2"):                         # hash() would differ between these runs
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=env, check=True)
        outputs.add(int(out.stdout.strip()))
    assert outputs == {term_index("err_quota_429")}


def test_repeated_words_saturate():
    once = weight(encode_document("quota alpha beta gamma", avgdl=4), "quota")
    ten = weight(encode_document(" ".join(["quota"] * 10), avgdl=10), "quota")
    assert once < ten < 10 * once
    assert ten < 2.2                                 # bounded by k1 + 1


def test_long_chunks_are_penalised():
    short = weight(encode_document("quota " + "x " * 5, avgdl=20), "quota")
    long = weight(encode_document("quota " + "x " * 60, avgdl=20), "quota")
    assert short > long


def test_vectors_have_sorted_unique_indices():
    vec = encode_document("rate limits rate limits quota ERR_QUOTA_429 " * 3, avgdl=10)
    assert vec.indices == sorted(set(vec.indices))
    assert len(vec.indices) == len(vec.values)


def test_query_vector_has_unit_weights():
    vec = encode_query("What does ERR_QUOTA_429 mean? quota quota")
    assert set(vec.values) == {1.0}
    assert len(vec.indices) == len(set(tokenize("ERR_QUOTA_429 mean quota")))


def test_empty_text_gives_empty_vector():
    assert encode_document("the a of", avgdl=10).indices == []
    assert encode_query("?").indices == []
