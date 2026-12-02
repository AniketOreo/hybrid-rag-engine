"""Phase 4: metadata filters and the reference RRF."""
import pytest
from qdrant_client import models

from app.filters import build_filter
from app.rrf import qdrant_rrf_k, rrf


def test_no_filter():
    assert build_filter(None) is None
    assert build_filter({}) is None


def test_single_value_and_list_values():
    flt = build_filter({"category": "api", "doc_id": ["errors", "retries"]})
    by_key = {c.key: c.match for c in flt.must}
    assert by_key["category"] == models.MatchValue(value="api")
    assert by_key["doc_id"] == models.MatchAny(any=["errors", "retries"])


@pytest.mark.parametrize("bad, message", [
    ({"author": "x"}, "unknown filter key"),
    ({"category": ""}, "must not be empty"),
    ({"category": []}, "1 to 20 values"),
    ({"category": [1, 2]}, "non-empty strings"),
    ({"category": 5}, "string or a list"),
])
def test_bad_filters_rejected(bad, message):
    with pytest.raises(ValueError, match=message):
        build_filter(bad)


def test_rrf_matches_hand_computation():
    # a: rank 1 in list 1, rank 2 in list 2 -> 1/61 + 1/62
    # b: rank 2 in list 1                    -> 1/62
    # c: rank 1 in list 2                    -> 1/61
    fused = dict(rrf([["a", "b"], ["c", "a"]]))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62)
    assert fused["c"] == pytest.approx(1 / 61)
    assert [item for item, _ in rrf([["a", "b"], ["c", "a"]])][0] == "a"


def test_agreement_beats_a_single_first_place():
    # second place in both lists outranks first place in only one
    fused = [item for item, _ in rrf([["x", "both"], ["y", "both"]])]
    assert fused[0] == "both"


def test_qdrant_constant_converts_zero_based_positions():
    assert qdrant_rrf_k(60) == 61
