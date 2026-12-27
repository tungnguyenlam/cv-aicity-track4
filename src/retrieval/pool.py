"""Hybrid Stage-1 pool (M5): per-query z-score fusion of full similarity matrices, with exact GT ranks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def zscore_gallery(sims: np.ndarray) -> np.ndarray:
    """Standardise each query over the whole gallery, so two retrievers become comparable."""
    s = np.asarray(sims, dtype=np.float32)
    return (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-6)


def fuse_sims(sims: Mapping[str, np.ndarray], weights: Mapping[str, float]) -> np.ndarray:
    out = None
    for name, w in weights.items():
        if w:
            part = w * zscore_gallery(sims[name])
            out = part if out is None else out + part
    if out is None:
        raise ValueError("all fusion weights are zero.")
    return out


def gt_ranks(fused: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """1-based rank of each query's single positive in the full gallery (ties count against it)."""
    row = np.arange(fused.shape[0])
    v = fused[row, gt][:, None]
    return (fused > v).sum(axis=1) + 1


def build_pool(sims: Mapping[str, np.ndarray], weights: Mapping[str, float], qids: Sequence[str],
               caps: Sequence[str], gids: Sequence[str], k: int, gt: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Top-``k`` records in the repo's candidate format (``s1_score`` = fused score), plus each retriever's score."""
    fused = fuse_sims(sims, weights)
    part = np.argpartition(-fused, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(part, np.argsort(-np.take_along_axis(fused, part, axis=1), axis=1, kind="stable"), axis=1)
    ranks = gt_ranks(fused, gt) if gt is not None else None
    recs = []
    for i, q in enumerate(qids):
        r: dict[str, Any] = {
            "query_id": str(q), "caption": caps[i].lower(), "caption_raw": caps[i],
            "candidates": [{"gallery_id": str(gids[j]), "s1_score": float(fused[i, j]),
                            **{f"s_{n}": float(m[i, j]) for n, m in sims.items()}} for j in order[i]],
        }
        if gt is not None:
            r["gt_gallery_id"] = str(gids[int(gt[i])])
            r["gt_rank"] = int(ranks[i])
        recs.append(r)
    return recs
