import numpy as np

from handy.calibration import FALLBACK_THRESHOLD, auto_threshold, trim_active_span


def entry(name, emb):
    return (name, emb, None, None, np.ones((len(emb), 2)))


def test_falls_back_without_enough_recordings():
    rng = np.random.default_rng(0)
    db = [entry("a", rng.normal(size=(5, 4))), entry("a", rng.normal(size=(5, 4)))]
    assert auto_threshold(db) == FALLBACK_THRESHOLD


def test_quantile_of_leave_one_out_scores():
    rng = np.random.default_rng(0)
    base_a, base_b = rng.normal(size=(6, 4)), rng.normal(size=(6, 4))
    db = [entry("a", base_a), entry("a", base_a + 0.01), entry("b", base_b), entry("b", base_b + 0.01)]
    threshold = auto_threshold(db, q=0.5)
    assert 0 < threshold < 0.05


def test_trim_active_span():
    landmarks = np.arange(6)
    presence = np.array([[0, 0], [0, 1], [1, 1], [0, 0], [1, 0], [0, 0]])
    lm, pr = trim_active_span(landmarks, presence)
    np.testing.assert_array_equal(lm, [1, 2, 3, 4])
    assert len(pr) == 4


def test_trim_keeps_everything_when_no_hand_seen():
    lm, _ = trim_active_span(np.arange(3), np.zeros((3, 2)))
    assert len(lm) == 3
