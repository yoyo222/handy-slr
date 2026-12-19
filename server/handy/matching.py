"""Partial DTW matching of query embeddings against registered sign prototypes.

A database entry is a tuple ``(name, embedding, npy_path, video_path, presence)``
where ``embedding`` is ``(T, 256)`` and ``presence`` is a ``(T, 2)`` per-hand
detection mask. :class:`handy.storage.Prototype` is the named form of the same tuple.
"""

from collections.abc import Sequence

import numpy as np
from numba import njit

# Weight of the per-hand visibility mismatch added to the alignment cost.
PRESENCE_LAMBDA = 0.3


@njit(inline="always")
def _euclidean(a: np.ndarray, b: np.ndarray) -> float:
    # Scalar loop instead of np.linalg.norm: no temporary array per cell, and no
    # BLAS dependency under numba's nopython mode.
    s = 0.0
    for k in range(a.shape[0]):
        d = a[k] - b[k]
        s += d * d
    return np.sqrt(s)


@njit
def partial_dtw(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Subsequence DTW of prototype ``y`` (M frames) inside query ``x`` (N frames).

    Returns, for every query frame i, the lowest cost of an alignment of the
    whole prototype that ends at or after frame i. The prototype may start
    anywhere in the query, which makes the match tolerant to signing speed and
    to where the sign falls inside the window.
    """
    n = x.shape[0]
    m = y.shape[0]
    dtw = np.empty((n, m))
    origins = np.empty((n, m))

    for i in range(n):
        dtw[i, 0] = _euclidean(x[i], y[0])
        origins[i, 0] = i
    for j in range(1, m):
        dtw[0, j] = _euclidean(x[0], y[j]) + dtw[0, j - 1]
        origins[0, j] = 0

    for i in range(1, n):
        for j in range(1, m):
            dist = _euclidean(x[i], y[j])
            diag = dtw[i - 1, j - 1]
            left = dtw[i, j - 1]
            up = dtw[i - 1, j]
            if diag <= left and diag <= up:
                dtw[i, j] = dist + diag
                origins[i, j] = origins[i - 1, j - 1]
            elif left < up:
                dtw[i, j] = dist + left
                origins[i, j] = origins[i, j - 1]
            else:
                dtw[i, j] = dist + up
                origins[i, j] = origins[i - 1, j]

    min_costs = dtw[:, -1]
    best = 1e9
    best_origin = origins[-1, -1]
    for i in range(n - 1, -1, -1):
        if i < best_origin:
            best += dtw[i, 0]
        if best > dtw[i, -1]:
            best = dtw[i, -1]
            best_origin = origins[i, -1]
        min_costs[i] = best
    return min_costs


def chunk_min(costs: np.ndarray, k: int) -> np.ndarray:
    """Minimum over consecutive chunks of ``k`` columns, padding the tail with inf."""
    rows, cols = costs.shape
    pad = (k - cols % k) % k
    if pad:
        costs = np.pad(costs, ((0, 0), (0, pad)), constant_values=np.inf)
    return costs.reshape(rows, -1, k).min(axis=2)


def visibility(presence: np.ndarray | None) -> np.ndarray | None:
    """Fraction of frames in which each hand was detected, shape ``(2,)``."""
    if presence is None or len(presence) == 0:
        return None
    return np.asarray(presence, dtype=np.float32).mean(axis=0)


def presence_penalty(query_vis: np.ndarray | None, proto_presence: np.ndarray | None) -> float:
    proto_vis = visibility(proto_presence)
    if query_vis is None or proto_vis is None:
        return 0.0
    return PRESENCE_LAMBDA * float(np.abs(query_vis - proto_vis).sum())


def classify(
    embeddings: np.ndarray,
    threshold: float,
    database: Sequence[tuple],
    chunk: int = 10,
    query_presence: np.ndarray | None = None,
):
    """Score a query window against every prototype.

    Returns ``(sequence, costs)``. ``costs`` has one row per prototype plus a
    final no-match row fixed at ``threshold``, reduced to the minimum over
    chunks of ``chunk`` frames. ``sequence`` is the run-length-collapsed list of
    winning class names, skipping no-match chunks.
    """
    query_vis = visibility(query_presence)
    rows = []
    names = []
    for entry in database:
        name, proto = entry[0], entry[1]
        proto_presence = entry[4] if len(entry) >= 5 else None
        cost = partial_dtw(embeddings, proto) / len(proto)
        rows.append(cost + presence_penalty(query_vis, proto_presence))
        names.append(name)
    rows.append(np.full((len(embeddings),), threshold))
    names.append(None)
    costs = chunk_min(np.array(rows), chunk)

    sequence = []
    previous = None
    for winner in np.argmin(costs, axis=0):
        if winner != len(database) and names[winner] != previous:
            previous = names[winner]
            sequence.append(previous)
    return sequence, costs
