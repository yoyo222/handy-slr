import numpy as np

from handy.decoder import SubtitleDecoder

NAMES = ["hello", "thanks", None]


def window(*winners):
    """Costs where each chunk's winner (an index into NAMES) has cost 0."""
    costs = np.ones((len(NAMES), len(winners)))
    for chunk, w in enumerate(winners):
        costs[w, chunk] = 0
    return costs


def test_emits_after_debounce():
    d = SubtitleDecoder(debounce=3)
    assert d.push(window(0, 0), NAMES) == ""
    assert d.push(window(0, 1, 1), NAMES) == "hello"


def test_does_not_repeat_until_interrupted():
    d = SubtitleDecoder(debounce=2)
    d.push(window(0, 0, 0), NAMES)
    assert d.push(window(0, 0, 0), NAMES) == "hello"
    d.push(window(2, 2, 2), NAMES)
    assert d.push(window(0, 0, 2), NAMES) == "hello hello"


def test_clears_after_idle_windows():
    d = SubtitleDecoder(debounce=1, clear_after=2)
    d.push(window(0), NAMES)
    assert d.push(window(2), NAMES) == "hello"
    assert d.push(window(2), NAMES) == ""


def test_keeps_last_words_only():
    d = SubtitleDecoder(debounce=1, max_words=2)
    for w in (0, 1, 0):
        d.push(window(w), NAMES)
    assert d.words == ["thanks", "hello"]
