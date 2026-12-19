"""Per-user calibration of the no-match threshold.

Each registered recording is scored against the other recordings of its own
class (leave-one-out). The threshold is a quantile of those genuine scores, so
it adapts to the user, the prototype strategy and the number of recordings.
"""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from .matching import partial_dtw, presence_penalty, visibility

# Used until there are at least MIN_SCORES leave-one-out scores
# (two classes with two recordings each).
FALLBACK_THRESHOLD = 0.35
MIN_SCORES = 4

# Operating point on the genuine-score distribution. At 0.5 half of all real
# signs are rejected by construction; on a 7-class self-recorded set,
# 0.5 / 0.8 / 0.9 recognized 3 / 5 / 6 of 8 signs. Higher favours recall.
QUANTILE = 0.8


def trim_active_span(landmarks, presence) -> tuple[np.ndarray, np.ndarray]:
    """Drop leading and trailing frames with no detected hand."""
    landmarks = np.asarray(landmarks)
    presence = np.asarray(presence)
    if len(presence) == 0:
        return landmarks, presence
    active = np.flatnonzero(presence.sum(axis=1) > 0)
    if len(active) == 0:
        return landmarks, presence
    lo, hi = active[0], active[-1] + 1
    return landmarks[lo:hi], presence[lo:hi]


def leave_one_out_scores(database: Sequence[tuple]) -> list[float]:
    by_class: dict[str, list[tuple]] = defaultdict(list)
    for entry in database:
        by_class[entry[0]].append(entry)

    scores = []
    for entries in by_class.values():
        if len(entries) < 2:
            continue
        for i, held_out in enumerate(entries):
            query = held_out[1]
            query_vis = visibility(held_out[4] if len(held_out) >= 5 else None)
            best = np.inf
            for j, other in enumerate(entries):
                if j == i:
                    continue
                proto = other[1]
                cost = float((partial_dtw(query, proto) / len(proto)).min())
                cost += presence_penalty(query_vis, other[4] if len(other) >= 5 else None)
                best = min(best, cost)
            if np.isfinite(best):
                scores.append(best)
    return scores


def auto_threshold(
    database: Sequence[tuple], q: float = QUANTILE, fallback: float = FALLBACK_THRESHOLD
) -> float:
    scores = leave_one_out_scores(database)
    if len(scores) < MIN_SCORES:
        return fallback
    return float(np.quantile(scores, q))
