"""Price-adjusted ranking (M5): soft one-to-one matching applied to the whole candidate list, not only rank 1.

Protocol fact: each query has one correct image and no image answers two queries. CH-SIA (M4) uses this only to
pick rank 1. Here the same constraint gives every gallery image ``j`` a price, and a query ranks its candidates by

    r_ij = s_ij - temp * lam_j,        lam_j >= 0,

where ``lam`` is the dual variable of "column sum <= 1" in the entropic matching

    max_P  sum_ij P_ij s_ij + temp * H(P)   s.t.  sum_j P_ij = 1 (candidates + a private 'none' slot),  sum_i P_ij <= 1.

An image wanted by one query keeps lam_j = 0, so its score does not change. An image claimed by several queries gets
more expensive for all of them; the query with the best alternative drops it first. Only the ordering inside each
candidate list changes. Scores must be on a comparable scale between queries up to a per-query shift.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def column_index(ids: Sequence[Sequence[str]]) -> tuple[np.ndarray, int]:
    """Map gallery ids (rectangular ``Q x K`` nested list) to dense column indices."""
    table: dict[str, int] = {}
    idx = np.array([[table.setdefault(str(g), len(table)) for g in row] for row in ids], dtype=np.int64)
    return idx, len(table)


def image_prices(
    scores: np.ndarray,
    cols: np.ndarray,
    n_cols: int,
    temp: float = 0.3,
    none_margin: float = 3.0,
    n_iter: int = 200,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lam [n_cols], P [Q, K])`` for the capacity-constrained entropic matching.

    ``none_margin``: score of the 'none' slot is ``row max - none_margin``; a query leaves the matching instead of
    paying more than about this much, so one crowded image cannot push a query to an unrelated candidate.
    """
    if temp <= 0:
        raise ValueError(f"temp must be positive, got {temp}.")
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 2 or s.shape != cols.shape or not np.isfinite(s).all():
        raise ValueError("scores/cols must be matching finite 2D arrays.")
    logk = (s - s.max(axis=1, keepdims=True)) / temp
    none = np.exp(-none_margin / temp)
    lam = np.zeros(n_cols)
    flat = cols.ravel()
    p = np.empty_like(logk)
    for _ in range(n_iter):
        e = np.exp(logk - lam[cols])
        p = e / (e.sum(axis=1, keepdims=True) + none)
        load = np.bincount(flat, weights=p.ravel(), minlength=n_cols)
        # multiplicative update for an inequality constraint: the price never goes below zero
        new = np.maximum(0.0, lam + np.log(np.maximum(load, 1e-300)))
        done = np.abs(new - lam).max() < tol
        lam = new
        if done:
            break
    return lam, p


def price_adjusted_scores(scores: np.ndarray, ids: Sequence[Sequence[str]], temp: float = 0.3,
                          none_margin: float = 3.0, strength: float = 1.0) -> np.ndarray:
    """``s_ij - strength * temp * lam_j``. ``strength=0`` returns the input ranking."""
    cols, n = column_index(ids)
    lam, _ = image_prices(scores, cols, n, temp=temp, none_margin=none_margin)
    return np.asarray(scores, dtype=np.float64) - strength * temp * lam[cols]
