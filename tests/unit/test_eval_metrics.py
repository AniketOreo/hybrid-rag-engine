import pytest

from eval.judge import ClaimVerdict, JudgeResult, faithfulness
from eval.metrics import first_rank, mean, percentile, recall_at_k, reciprocal_rank

FOUND = [{"x"}, {"a"}, {"a"}, {"b"}, {"y"}]


@pytest.mark.parametrize("k, expected", [(1, 0), (2, 0.5), (3, 0.5), (4, 1), (5, 1)])
def test_recall_at_k_counts_each_target_once(k, expected):
    assert recall_at_k(FOUND, {"a", "b"}, k) == expected


def test_reciprocal_rank():
    assert first_rank(FOUND, {"a", "b"}) == 2 and reciprocal_rank(2) == 0.5
    assert first_rank(FOUND, {"missing"}) is None and reciprocal_rank(None) == 0


def test_mean_skips_missing_values_and_percentile():
    assert mean([1.0, None, 0.5]) == 0.75 and mean([None]) is None
    assert percentile(list(range(101)), 95) == 95 and percentile([], 95) is None


def test_faithfulness():
    def verdict(*supported):
        return JudgeResult(claims=[ClaimVerdict(claim="c", supported=s) for s in supported])
    assert faithfulness(verdict(True, True, False)) == pytest.approx(2 / 3)
    assert faithfulness(verdict()) is None
