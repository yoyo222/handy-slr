import numpy as np
import pytest

from handy.matching import chunk_min, classify, partial_dtw, presence_penalty


def brute_force_partial_dtw(x, y):
    """Min over start s <= end i of the full DTW of y against x[s:i+1], suffix-minimized."""
    n = len(x)
    best_end = np.full(n, np.inf)
    for s in range(n):
        seg = x[s:]
        d = np.linalg.norm(seg[:, None] - y[None], axis=2)
        acc = np.full_like(d, np.inf)
        acc[0, 0] = d[0, 0]
        for i in range(len(seg)):
            for j in range(len(y)):
                if i == j == 0:
                    continue
                prev = min(
                    acc[i - 1, j - 1] if i and j else np.inf,
                    acc[i - 1, j] if i else np.inf,
                    acc[i, j - 1] if j else np.inf,
                )
                acc[i, j] = d[i, j] + prev
        best_end[s:] = np.minimum(best_end[s:], acc[:, -1])
    return np.minimum.accumulate(best_end[::-1])[::-1]


def test_exact_copy_costs_zero():
    rng = np.random.default_rng(0)
    proto = rng.normal(size=(6, 8))
    query = np.concatenate([rng.normal(size=(5, 8)), proto, rng.normal(size=(4, 8))])
    assert partial_dtw(query, proto).min() == pytest.approx(0.0)


def test_cost_is_bounded_by_brute_force_and_finite():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(12, 4)), rng.normal(size=(5, 4))
    fast = partial_dtw(x, y)
    assert np.all(np.isfinite(fast))
    assert fast.min() == pytest.approx(brute_force_partial_dtw(x, y).min())


def test_chunk_min_pads_with_inf():
    costs = np.arange(10, dtype=float).reshape(1, 10)
    np.testing.assert_array_equal(chunk_min(costs, 4), [[0, 4, 8]])


def test_presence_penalty():
    assert presence_penalty(None, np.ones((3, 2))) == 0.0
    query = np.array([1.0, 0.0])
    assert presence_penalty(query, np.ones((4, 2))) == pytest.approx(0.3)


def test_classify_picks_matching_sign_and_rejects_noise():
    rng = np.random.default_rng(2)
    hello, thanks = rng.normal(size=(8, 16)), rng.normal(size=(8, 16))
    database = [
        ("hello", hello, None, None, np.ones((8, 2))),
        ("thanks", thanks, None, None, np.ones((8, 2))),
    ]
    query = np.concatenate([hello, hello, hello, hello[:6]])
    sequence, costs = classify(query, threshold=0.5, database=database, chunk=10)
    assert sequence == ["hello"]
    assert costs.shape == (3, 3)

    noise = rng.normal(size=(30, 16)) * 10
    sequence, _ = classify(noise, threshold=0.5, database=database, chunk=10)
    assert sequence == []
