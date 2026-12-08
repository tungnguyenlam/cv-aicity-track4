"""Entropy-weighted Confidence-Hierarchical Soft-Injective Assignment (CH-SIA)."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute normalized Shannon entropy ``H_hat(p) in [0, 1]`` along the last axis.

    Args:
        probs: 1D ``[K]`` or 2D ``[N_q, K]`` non-negative probability array.

    Returns:
        Normalized entropy values in ``[0.0, 1.0]`` with shape ``[N_q]`` (or ``()``
        for 1D inputs).
    """
    p_arr = np.asarray(probs, dtype=np.float64)
    if p_arr.ndim not in (1, 2) or p_arr.size == 0:
        raise ValueError(f"probs must be non-empty 1D or 2D, got shape {p_arr.shape}.")
    if np.isnan(p_arr).any():
        raise ValueError("probs contains NaN values.")
    if np.any(p_arr < -1e-6):
        raise ValueError("probs must be non-negative.")

    p_arr = np.maximum(p_arr, 0.0)
    k = p_arr.shape[-1]
    if k == 1:
        return np.zeros(p_arr.shape[:-1], dtype=np.float64)

    row_sums = p_arr.sum(axis=-1, keepdims=True)
    p_norm = np.where(row_sums > 0.0, p_arr / np.maximum(row_sums, 1e-12), 1.0 / k)

    positive = p_norm > 0.0
    safe_p = np.where(positive, p_norm, 1.0)
    entropy = -np.sum(np.where(positive, p_norm * np.log(safe_p), 0.0), axis=-1)
    return np.clip(entropy / np.log(k), 0.0, 1.0)


def solve_chsia(
    sims_or_probs: np.ndarray,
    top_k: int = 20,
    temp: float = 0.015,
    entropy_weighted: bool = True,
    slack_base: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve Confidence-Hierarchical Soft-Injective Assignment (CH-SIA).

    Restricts candidate gallery columns to the union of each query's Top-K
    entries, computes normalized Shannon entropy ``H_hat(p_q)`` over Top-K
    temperature-scaled softmax probabilities, and solves linear assignment on the
    entropy-weighted regret matrix.

    When ``slack_base > 0``, each query receives a dedicated slack option with
    penalty ``Delta_q = slack_base * (1 - H_hat(p_q))`` so low-entropy queries
    resist yielding while high-entropy queries can flex smoothly onto slack
    (falling back to their unconstrained Top-1) rather than taking a poor match.
    When ``slack_base == 0``, performs pure entropy-weighted 1-to-1 assignment via
    ``scipy.optimize.linear_sum_assignment``.

    Returns:
        ``(assigned_top1_gallery_indices, stats_dict)`` where ``stats_dict``
        contains ``solve_ms``, ``collision_pct``, ``mean_entropy``,
        ``slack_used_count``, ``unique_top1``, ``n_queries``, and
        ``n_candidates_union``.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")
    if temp <= 0.0:
        raise ValueError(f"temp must be positive, got {temp}.")
    if slack_base < 0.0:
        raise ValueError(f"slack_base must be non-negative, got {slack_base}.")

    scores = np.asarray(sims_or_probs, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
        raise ValueError(f"sims_or_probs must be non-empty 2D, got shape {scores.shape}.")
    if np.isnan(scores).any():
        raise ValueError("sims_or_probs contains NaN values.")

    t0 = time.perf_counter()
    n_q, n_g = scores.shape
    kk = min(top_k, n_g)

    if kk < n_g:
        raw_idx = np.argpartition(-scores, kk - 1, axis=1)[:, :kk]
        raw_scores = np.take_along_axis(scores, raw_idx, axis=1)
    else:
        raw_idx = np.tile(np.arange(n_g, dtype=np.int64), (n_q, 1))
        raw_scores = scores

    order = np.argsort(-raw_scores, axis=1, kind="stable")
    part_idx = np.take_along_axis(raw_idx, order, axis=1)
    part_scores = np.take_along_axis(raw_scores, order, axis=1)

    shifted = (part_scores - part_scores[:, :1]) / temp
    exp_s = np.exp(shifted)
    probs = exp_s / (exp_s.sum(axis=1, keepdims=True) + 1e-12)
    entropy = compute_normalized_entropy(probs)

    weights = (1.5 - entropy) if entropy_weighted else np.ones(n_q, dtype=np.float64)

    unique_cols, inv_cols = np.unique(part_idx, return_inverse=True)
    n_c = int(unique_cols.size)
    mapped_cols = inv_cols.reshape(n_q, kk)

    regrets = weights[:, None] * (part_scores[:, :1] - part_scores)
    max_regret = float(np.max(regrets)) if regrets.size > 0 else 0.0
    big_cost = max(1e6, 100.0 * (max_regret + float(slack_base) + 1.0))

    total_cols = n_c + n_q if slack_base > 0.0 else n_c
    cost = np.full((n_q, total_cols), big_cost, dtype=np.float64)

    row_arange = np.arange(n_q)
    cost[row_arange[:, None], mapped_cols] = regrets

    if slack_base > 0.0:
        # Tiny positive offset ensures uncontested queries strictly prefer Top-1 over slack
        # even when H_hat == 1.0 makes (1 - H_hat) == 0.
        slack_penalties = slack_base * (1.0 - entropy) + 1e-9
        cost[row_arange, n_c + row_arange] = slack_penalties

    row_ind, col_ind = linear_sum_assignment(cost)

    assigned = part_idx[:, 0].copy()
    slack_used_count = 0
    for r, c in zip(row_ind, col_ind):
        if c < n_c and cost[r, c] < big_cost * 0.5:
            assigned[r] = int(unique_cols[c])
        else:
            assigned[r] = int(part_idx[r, 0])
            slack_used_count += 1

    # Any unassigned rows (only possible if slack_base == 0 and n_q > n_c) also fall back.
    if len(row_ind) < n_q:
        slack_used_count += n_q - len(row_ind)

    counts = Counter(assigned.tolist())
    colliding_queries = sum(1 for g in assigned.tolist() if counts[g] > 1)
    solve_ms = (time.perf_counter() - t0) * 1000.0

    stats: dict[str, Any] = {
        "solve_ms": round(float(solve_ms), 3),
        "collision_pct": round(100.0 * colliding_queries / n_q, 4),
        "mean_entropy": round(float(np.mean(entropy)), 6),
        "slack_used_count": int(slack_used_count),
        "unique_top1": int(len(counts)),
        "n_queries": int(n_q),
        "n_candidates_union": int(n_c),
    }
    return assigned, stats
