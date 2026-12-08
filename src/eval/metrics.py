"""Unified retrieval evaluation metrics for PAB2025, val_syn_18x, and PAB2026."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


def _normalize_gt_entry(entry: int | np.integer | Iterable[int], n_g: int) -> set[int]:
    """Convert a single-positive index or iterable of positives to a validated set[int]."""
    if isinstance(entry, (int, np.integer)):
        positives = {int(entry)}
    else:
        positives = {int(x) for x in entry}
    if not positives:
        raise ValueError("Ground-truth positive set must not be empty.")
    for idx in positives:
        if idx < 0 or idx >= n_g:
            raise ValueError(f"Ground-truth index {idx} out of range [0, {n_g}).")
    return positives


def _compute_margins(sims: np.ndarray) -> np.ndarray:
    """Compute top-1 minus top-2 similarity margin for each query row."""
    n_q, n_g = sims.shape
    if n_g < 2:
        return np.zeros(n_q, dtype=np.float64)
    if n_g == 2:
        top2_sorted = np.sort(sims, axis=1)[:, ::-1]
    else:
        top2_idx = np.argpartition(-sims, 1, axis=1)[:, :2]
        top2_scores = np.take_along_axis(sims, top2_idx, axis=1)
        top2_sorted = np.sort(top2_scores, axis=1)[:, ::-1]
    return (top2_sorted[:, 0] - top2_sorted[:, 1]).astype(np.float64)


def _single_positive_rank(row: np.ndarray, gt_idx: int) -> int:
    """Return 1-indexed rank of gt_idx under descending stable sort without full argsort."""
    gt_score = row[gt_idx]
    strictly_greater = int(np.sum(row > gt_score))
    earlier_ties = int(np.sum(row[:gt_idx] == gt_score)) if gt_idx > 0 else 0
    return strictly_greater + earlier_ties + 1


def _query_ap_and_first_rank(
    row: np.ndarray,
    gt_set: set[int],
    assigned_top1: int | None = None,
    max_rank: int | None = None,
) -> tuple[float, int | None]:
    """Compute Average Precision and 1-indexed first hit rank for one query."""
    if len(gt_set) == 1 and assigned_top1 is None and max_rank is None:
        gt_idx = next(iter(gt_set))
        rank = _single_positive_rank(row, gt_idx)
        return 1.0 / rank, rank

    order = np.argsort(-row, kind="stable")
    if assigned_top1 is not None:
        # Place assigned_top1 at rank 1 while preserving score order for remaining items.
        rest = order[order != assigned_top1]
        order = np.concatenate([np.array([assigned_top1], dtype=order.dtype), rest])

    if max_rank is not None:
        order = order[:max_rank]

    hits: list[int] = []
    remaining = len(gt_set)
    for pos, g_idx in enumerate(order, start=1):
        if int(g_idx) in gt_set:
            hits.append(pos)
            remaining -= 1
            if remaining == 0:
                break

    if not hits:
        return 0.0, None

    ap = sum((j + 1) / rank for j, rank in enumerate(hits)) / len(gt_set)
    return float(ap), hits[0]


def compute_retrieval_metrics(
    sims: np.ndarray,
    gt_indices: Sequence[int | Iterable[int]] | None = None,
    assigned_top1: Sequence[int] | np.ndarray | None = None,
    max_rank: int | None = None,
    quantiles: Sequence[int | float] = (10, 25, 50, 75, 90),
) -> dict[str, Any]:
    """Compute unified retrieval, collision, and margin metrics.

    Args:
        sims: Similarity matrix of shape [N_queries, N_gallery].
        gt_indices: Optional ground truth per query, supporting both single-positive
            (``list[int]``) and multi-positive (``list[set[int]]``). When ``None``,
            only label-free metrics (``unique_top1``, ``collision_pct``,
            ``margin_quantiles``) are populated and supervised fields are ``None``.
        assigned_top1: Optional 1-to-1 assigned Top-1 gallery index per query.
        max_rank: Optional rank cutoff for AP/Recall computation (``None`` = full).
        quantiles: Percentiles (0..100) to compute over Top1-Top2 margins.

    Returns:
        Dictionary containing ``mAP``, ``R@1``, ``R@5``, ``R@10``, ``R@12``,
        ``unique_top1``, ``collision_pct``, and ``margin_quantiles``.
    """
    sims_arr = np.asarray(sims, dtype=np.float64)
    if sims_arr.ndim != 2:
        raise ValueError(f"Expected 2D similarity matrix, got shape {sims_arr.shape}.")
    n_q, n_g = sims_arr.shape
    if n_q == 0 or n_g == 0:
        raise ValueError(f"Similarity matrix must be non-empty, got shape {sims_arr.shape}.")
    if np.isnan(sims_arr).any():
        raise ValueError("Similarity matrix contains NaN values.")
    if max_rank is not None and max_rank <= 0:
        raise ValueError(f"max_rank must be positive, got {max_rank}.")

    if assigned_top1 is not None:
        top1_arr = np.asarray(assigned_top1, dtype=np.int64)
        if top1_arr.shape != (n_q,):
            raise ValueError(f"assigned_top1 shape {top1_arr.shape} does not match ({n_q},).")
        if np.any((top1_arr < 0) | (top1_arr >= n_g)):
            raise ValueError(f"assigned_top1 contains indices outside [0, {n_g}).")
    else:
        top1_arr = np.argmax(sims_arr, axis=1).astype(np.int64)

    top1_list = top1_arr.tolist()
    counts = Counter(top1_list)
    colliding_queries = sum(1 for idx in top1_list if counts[idx] > 1)

    margins = _compute_margins(sims_arr)
    margin_quantiles = {
        f"p{int(q) if float(q).is_integer() else q}": round(float(np.percentile(margins, q)), 6)
        for q in quantiles
    }

    result: dict[str, Any] = {
        "mAP": None,
        "R@1": None,
        "R@5": None,
        "R@10": None,
        "R@12": None,
        "unique_top1": len(counts),
        "collision_pct": round(100.0 * colliding_queries / n_q, 4),
        "margin_quantiles": margin_quantiles,
    }

    if gt_indices is None:
        return result

    if len(gt_indices) != n_q:
        raise ValueError(f"gt_indices length {len(gt_indices)} != number of queries {n_q}.")

    ap_sum = 0.0
    r1 = r5 = r10 = r12 = 0
    for qi in range(n_q):
        gt_set = _normalize_gt_entry(gt_indices[qi], n_g)
        t1 = int(top1_arr[qi]) if assigned_top1 is not None else None
        ap, first_rank = _query_ap_and_first_rank(
            sims_arr[qi], gt_set, assigned_top1=t1, max_rank=max_rank
        )
        ap_sum += ap
        if first_rank is not None:
            r1 += int(first_rank <= 1)
            r5 += int(first_rank <= 5)
            r10 += int(first_rank <= 10)
            r12 += int(first_rank <= 12)

    result.update(
        {
            "mAP": round(100.0 * ap_sum / n_q, 4),
            "R@1": round(100.0 * r1 / n_q, 4),
            "R@5": round(100.0 * r5 / n_q, 4),
            "R@10": round(100.0 * r10 / n_q, 4),
            "R@12": round(100.0 * r12 / n_q, 4),
        }
    )
    return result
