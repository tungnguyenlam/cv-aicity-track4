"""M5 decision layer: fuse pool + reranker scores, price-adjust them, then settle rank 1 with CH-SIA.

A config is ``{w, weights, scale, temp, none_margin, strength, final}``:

- ``weights``: reranker name -> weight inside the reranker part; ``w``: reranker part vs pool score.
- ``strength``: 0 = no price adjustment, 1 = full dual price.
- ``final``: also move the CH-SIA pick to rank 1 (on the price-adjusted scores).
- ``refine``: scorer name -> weight for second-pass scorers that only saw the top-n of the first pass; each adds
  ``weight * z`` with z standardised over the pairs it scored. Pairs it did not score are left unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.assignment.chsia import solve_chsia_candidates
from src.assignment.price_rank import column_index, image_prices

DROPPED = -50.0  # score of a candidate that is not in the (sub-)gallery


def score_matrices(records: Sequence[Mapping[str, Any]], caches: Mapping[str, Mapping], k: int) -> dict[str, np.ndarray]:
    """``(Q, k)`` matrices: ``pool`` score and one logit matrix per reranker cache. Missing pairs raise."""
    out = {"pool": np.array([[c["s1_score"] for c in r["candidates"][:k]] for r in records], dtype=np.float64)}
    for name, cache in caches.items():
        try:
            out[name] = np.array([[float(cache[(str(r["query_id"]), str(c["gallery_id"]))]["logit"])
                                   for c in r["candidates"][:k]] for r in records])
        except KeyError as exc:
            raise KeyError(f"cache {name!r} misses pair {exc}") from None
    return out


def partial_matrix(records: Sequence[Mapping[str, Any]], cache: Mapping, k: int, seen: Sequence[set]) -> np.ndarray:
    """Second-pass logits, NaN where the pair is outside that query's second-pass list ``seen[i]``."""
    out = np.full((len(records), k), np.nan)
    for i, r in enumerate(records):
        for j, c in enumerate(r["candidates"][:k]):
            if c["gallery_id"] in seen[i]:
                out[i, j] = float(cache[(str(r["query_id"]), str(c["gallery_id"]))]["logit"])
    return out


def _z(x: np.ndarray) -> np.ndarray:
    """Row z-score over the finite entries; NaN entries (and rows without any) become 0."""
    m = np.isfinite(x)
    n = np.maximum(m.sum(1, keepdims=True), 1)
    v = np.where(m, x, 0.0)
    mu = v.sum(1, keepdims=True) / n
    sd = np.sqrt((np.where(m, x - mu, 0.0) ** 2).sum(1, keepdims=True) / n)
    return np.where(m, (v - mu) / (sd + 1e-6), 0.0)


def fused_scores(mats: Mapping[str, np.ndarray], cfg: Mapping[str, Any], keep: np.ndarray | None = None) -> np.ndarray:
    """Pool + reranker + second-pass scores, ``(Q, k)``. Candidates outside ``keep`` do not count and score ``DROPPED``."""
    cut = (lambda x: x) if keep is None else (lambda x: np.where(keep, x, np.nan))
    rr = sum(v * _z(cut(mats[n])) for n, v in cfg["weights"].items())
    s = cfg["w"] * _z(cut(rr)) + (1 - cfg["w"]) * _z(cut(mats["pool"]))
    for name, v in cfg.get("refine", {}).items():
        s = s + v * _z(cut(mats[name]))
    return s if keep is None else np.where(keep, s, DROPPED)


def settle(s: np.ndarray, ids: Sequence[Sequence[str]], cfg: Mapping[str, Any]) -> np.ndarray:
    """Candidate positions in final order after price adjustment and the CH-SIA pick, ``(Q, k)``."""
    if cfg.get("strength", 0) > 0 or cfg.get("final"):
        cols, n = column_index(ids)
    if cfg.get("strength", 0) > 0:
        lam, _ = image_prices(s, cols, n, temp=cfg["temp"], none_margin=cfg["none_margin"])
        s = s - cfg["strength"] * cfg["temp"] * lam[cols]
    order = np.argsort(-s, axis=1, kind="stable")
    if cfg.get("final"):
        top = order[:, : cfg.get("k_assign", 10)]
        pick, _ = solve_chsia_candidates(np.take_along_axis(cols, top, 1), np.take_along_axis(s, top, 1),
                                         temp=0.3, slack_base=3.0)
        pos = (np.take_along_axis(cols, order, 1) == pick[:, None]).argmax(axis=1)
        for i, p in enumerate(pos):
            if p:
                order[i, 1 : p + 1], order[i, 0] = order[i, :p].copy(), order[i, p]
    return order


def rank_all(mats: Mapping[str, np.ndarray], ids: Sequence[Sequence[str]], cfg: Mapping[str, Any]) -> np.ndarray:
    """Candidate positions in final order, ``(Q, k)``."""
    return settle(fused_scores(mats, cfg), ids, cfg)


def ranks_of(order: np.ndarray, records: Sequence[Mapping[str, Any]], ids: Sequence[Sequence[str]]) -> np.ndarray:
    """1-based GT ranks; a GT outside the top-k keeps its full-gallery pool rank."""
    out = np.array([int(r["gt_rank"]) for r in records])
    for i, r in enumerate(records):
        row = ids[i]
        if r["gt_gallery_id"] in row:
            out[i] = int(np.flatnonzero(order[i] == row.index(r["gt_gallery_id"]))[0]) + 1
    return out


def paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% bootstrap CI of ``mAP(b) - mAP(a)`` in points, from per-query ranks."""
    d = 100 * (1 / b - 1 / a)
    idx = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
