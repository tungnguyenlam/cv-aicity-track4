"""Multi-source score fusion over a fixed Stage-1 candidate list, with exact single-positive metrics.

A candidate file (``scripts/dump_stage1_cands.py``) holds, per query, the Stage-1 top-K gallery ids and
per-candidate scores. Every scorer (Stage 1, pointwise reranker per aspect, embedding aspect scores) becomes a
``(Q, K)`` matrix aligned with those ids. Fusion only reorders inside the top-K; a ground truth outside the
top-K keeps its full Stage-1 rank, so mAP stays exact.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def load_cands(path: str | Path, n_queries: int | None = None, k: int | None = None) -> dict[str, Any]:
    """Load a candidate file, optionally keeping the first ``n_queries`` queries and top ``k`` candidates."""
    data = json.loads(Path(path).read_text())
    queries = data["queries"][:n_queries] if n_queries else data["queries"]
    if k is not None:
        cut = []
        for q in queries:
            q = dict(q)
            for key, val in list(q.items()):
                if isinstance(val, list) and len(val) == len(q["ids"]):
                    q[key] = val[:k]
            cut.append(q)
        queries = cut
    data = dict(data)
    data["queries"] = queries
    data["k"] = len(queries[0]["ids"]) if queries else 0
    return data


def gt_arrays(queries: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``gt_pos`` (index of the GT in the candidate list, -1 if absent) and ``gt_rank`` (full Stage-1 rank)."""
    pos = np.full(len(queries), -1, dtype=np.int64)
    rank = np.zeros(len(queries), dtype=np.int64)
    for i, q in enumerate(queries):
        if q.get("gt_id") is None:
            raise ValueError(f"query {q['query_id']} has no gt_id: metrics need a labeled dataset")
        ids = q["ids"]
        if q["gt_id"] in ids:
            pos[i] = ids.index(q["gt_id"])
            rank[i] = pos[i] + 1
        else:
            rank[i] = int(q["gt_rank"])
    return pos, rank


def field_matrix(queries: Sequence[Mapping[str, Any]], field: str) -> np.ndarray:
    """Stack a per-candidate field (e.g. ``s1``, ``e_app``) into a ``(Q, K)`` float matrix."""
    return np.asarray([q[field] for q in queries], dtype=np.float64)


def cache_matrix(
    queries: Sequence[Mapping[str, Any]],
    cache: Any,
    key: str = "logit",
    allow_missing: bool = False,
) -> np.ndarray:
    """Look up ``(query_id, gallery_id)`` scores in a ``RerankScoreCache`` (or mapping) as a ``(Q, K)`` matrix."""
    out = np.full((len(queries), len(queries[0]["ids"]) if queries else 0), np.nan, dtype=np.float64)
    for i, q in enumerate(queries):
        for j, gid in enumerate(q["ids"]):
            entry = cache.get(str(q["query_id"]), str(gid)) if hasattr(cache, "get") else None
            if entry is not None and entry.get(key) is not None:
                out[i, j] = float(entry[key])
    n_missing = int(np.isnan(out).sum())
    if n_missing and not allow_missing:
        raise KeyError(f"{n_missing} of {out.size} (query, candidate) pairs are missing from the cache")
    return out


def zscore_rows(x: np.ndarray) -> np.ndarray:
    """Standardize each row (per-query) to zero mean and unit variance."""
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    return (x - mu) / (sd + 1e-6)


def rank_rows(x: np.ndarray) -> np.ndarray:
    """1-based descending rank of each entry within its row (stable on ties)."""
    order = np.argsort(-x, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(x.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, x.shape[1] + 1)[None, :]
    return ranks


def fuse(
    mats: Mapping[str, np.ndarray],
    weights: Mapping[str, float],
    method: str = "z",
    rrf_k: float = 60.0,
) -> np.ndarray:
    """Weighted fusion of score matrices: ``z`` = sum of w * per-query z-scores, ``rrf`` = sum of w / (rrf_k + rank)."""
    if method not in ("z", "rrf"):
        raise ValueError(f"method must be 'z' or 'rrf', got {method!r}")
    used = {name: w for name, w in weights.items() if w != 0.0}
    if not used:
        raise ValueError("at least one non-zero weight is required")
    out = None
    for name, w in used.items():
        if name not in mats:
            raise KeyError(f"no score matrix named {name!r}; have {sorted(mats)}")
        part = zscore_rows(mats[name]) if method == "z" else 1.0 / (rrf_k + rank_rows(mats[name]))
        out = w * part if out is None else out + w * part
    return out


def order_from_scores(scores: np.ndarray) -> np.ndarray:
    """Candidate positions sorted by descending score (stable, so Stage-1 order breaks ties)."""
    return np.argsort(-scores, axis=1, kind="stable")


def refine_top(
    order: np.ndarray,
    base: np.ndarray,
    extra: np.ndarray,
    weight: float,
    n: int,
) -> np.ndarray:
    """Re-sort only the first ``n`` positions of ``order`` by ``z(base) + weight * z(extra)`` over those n.

    ``base`` and ``extra`` are ``(Q, K)`` matrices indexed by candidate position (NaN allowed outside the top-n).
    """
    rows = np.arange(order.shape[0])[:, None]
    top = order[:, :n]
    b = zscore_rows(base[rows, top])
    e = zscore_rows(extra[rows, top])
    new_top = np.take_along_axis(top, np.argsort(-(b + weight * e), axis=1, kind="stable"), axis=1)
    return np.concatenate([new_top, order[:, n:]], axis=1)


def ranks_from_order(order: np.ndarray, gt_pos: np.ndarray, gt_rank: np.ndarray) -> np.ndarray:
    """1-based GT rank after reordering; a GT outside the candidate list keeps its Stage-1 rank."""
    ranks = gt_rank.copy()
    inside = gt_pos >= 0
    hit = order[inside] == gt_pos[inside][:, None]
    ranks[inside] = hit.argmax(axis=1) + 1
    return ranks


def metrics_from_ranks(ranks: np.ndarray) -> dict[str, float]:
    """Single-positive mAP (= mean reciprocal rank) and R@1/5/10, in percent."""
    r = np.asarray(ranks, dtype=np.float64)
    return {
        "mAP": round(100.0 * float(np.mean(1.0 / r)), 2),
        "R@1": round(100.0 * float(np.mean(r <= 1)), 2),
        "R@5": round(100.0 * float(np.mean(r <= 5)), 2),
        "R@10": round(100.0 * float(np.mean(r <= 10)), 2),
        "n": int(len(r)),
    }


def evaluate_order(order: np.ndarray, gt_pos: np.ndarray, gt_rank: np.ndarray, idx: np.ndarray | None = None) -> dict:
    """Metrics of a candidate ordering, optionally on a query subset ``idx``."""
    ranks = ranks_from_order(order, gt_pos, gt_rank)
    return metrics_from_ranks(ranks if idx is None else ranks[idx])


def split_halves(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic random split of ``n`` queries into a selection half and a report half."""
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2 :])


def grid_sweep(
    mats: Mapping[str, np.ndarray],
    gt_pos: np.ndarray,
    gt_rank: np.ndarray,
    grid: Mapping[str, Sequence[float]],
    methods: Sequence[str] = ("z", "rrf"),
    select_idx: np.ndarray | None = None,
    report_idx: np.ndarray | None = None,
    sort_key: str = "mAP",
) -> list[dict[str, Any]]:
    """Evaluate every weight combination; rows are sorted by ``sort_key`` on the selection subset."""
    names = list(grid)
    rows: list[dict[str, Any]] = []
    for method in methods:
        for combo in itertools.product(*(grid[n] for n in names)):
            weights = dict(zip(names, combo))
            if not any(weights.values()):
                continue
            order = order_from_scores(fuse(mats, weights, method=method))
            row: dict[str, Any] = {"method": method, **weights}
            row["select"] = evaluate_order(order, gt_pos, gt_rank, select_idx)
            if report_idx is not None:
                row["report"] = evaluate_order(order, gt_pos, gt_rank, report_idx)
            rows.append(row)
    rows.sort(key=lambda r: -r["select"][sort_key])
    return rows
