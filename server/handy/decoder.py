"""Turns per-chunk match costs into a stable subtitle line."""

from collections.abc import Sequence

import numpy as np


class SubtitleDecoder:
    """Debounced decoding of chunk winners into words.

    A sign is emitted once it wins ``debounce`` consecutive chunks, and not
    again until something else wins in between. The line keeps the last
    ``max_words`` words and is cleared after ``clear_after`` windows with no
    new word.
    """

    def __init__(self, debounce: int = 3, max_words: int = 15, clear_after: int = 8):
        self.debounce = debounce
        self.max_words = max_words
        self.clear_after = clear_after
        self.reset()

    def reset(self) -> None:
        self.words: list[str] = []
        self.run_label: str | None = None
        self.run_len = 0
        self.last_emitted: str | None = None
        self.idle_windows = 0

    def push(self, costs: np.ndarray, names: Sequence[str | None]) -> str:
        """``costs`` is (len(names), chunks); a ``None`` name is the no-match row."""
        emitted = []
        for winner in np.argmin(costs, axis=0):
            label = names[winner]
            if label == self.run_label:
                self.run_len += 1
            else:
                self.run_label, self.run_len = label, 1
            if self.run_label is not None and self.run_len == self.debounce:
                if self.run_label != self.last_emitted:
                    emitted.append(self.run_label)
                    self.last_emitted = self.run_label
            if self.run_label is None and self.run_len >= self.debounce:
                self.last_emitted = None

        if emitted:
            self.words = (self.words + emitted)[-self.max_words :]
            self.idle_windows = 0
        else:
            self.idle_windows += 1
            if self.idle_windows == self.clear_after:
                self.words = []
                self.idle_windows = 0
        return " ".join(self.words)
