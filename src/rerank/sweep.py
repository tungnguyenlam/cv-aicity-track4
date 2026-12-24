"""Offline Stage-2 fusion and exact single-GT ranking metrics over cached reranker scores.

A record's final ranking is: its top-``k`` Stage-1 candidates re-sorted by
``w * z(s2) + (1 - w) * z(s1)`` (z-scored within those ``k``), then the rest of the Stage-1 list unchanged.
Because only the top ``k`` are permuted, a GT outside them keeps its Stage-1 ``gt_rank``, so mAP stays exact
even when the GT is outside the dumped candidate list.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def fuse_record(
    rec: Mapping[str, Any],
    s2: Mapping[tuple[str, str], Mapping[str, Any]],
    k: int,
    w: float,
    key: str = "logit",
) -> list[str] | None:
    """Return the fused gallery-id order for one record, or ``None`` if any top-``k`` pair is unscored."""
    cands = rec["candidates"]
    head = cands[:k]
    qid = str(rec["query_id"])
    vals = []
    for c in head:
        e = s2.get((qid, str(c["gallery_id"])))
        if e is None or e.get(key) is None:
            return None
        vals.append(float(e[key]))
    s1 = np.array([float(c["s1_score"]) for c in head])
    s2v = np.array(vals)
    z = lambda x: (x - x.mean()) / (x.std() + 1e-6)  # noqa: E731
    score = w * z(s2v) + (1.0 - w) * z(s1)
    order = sorted(range(len(head)), key=lambda i: (-score[i], -s1[i], i))
    return [str(head[i]["gallery_id"]) for i in order] + [str(c["gallery_id"]) for c in cands[k:]]


def gt_rank_after(rec: Mapping[str, Any], ranking: Sequence[str]) -> int:
    """1-based GT rank in ``ranking``; falls back to the Stage-1 ``gt_rank`` when GT is not listed."""
    gt = str(rec["gt_gallery_id"])
    try:
        return ranking.index(gt) + 1
    except ValueError:
        return int(rec["gt_rank"])


def rank_metrics(ranks: Sequence[int]) -> dict[str, float]:
    r = np.asarray(ranks, dtype=np.float64)
    return {
        "mAP": round(100.0 * float(np.mean(1.0 / r)), 2),
        "R@1": round(100.0 * float(np.mean(r <= 1)), 2),
        "R@5": round(100.0 * float(np.mean(r <= 5)), 2),
        "R@10": round(100.0 * float(np.mean(r <= 10)), 2),
    }


def apply_config(
    records: Sequence[Mapping[str, Any]],
    s2: Mapping[tuple[str, str], Mapping[str, Any]],
    routed: Sequence[bool],
    k: int,
    w: float,
    key: str = "logit",
) -> tuple[list[list[str]], dict[str, Any]]:
    """Fused rankings for all records (unrouted / unscored records keep Stage-1 order) + flip stats."""
    out: list[list[str]] = []
    flips = missing = 0
    for rec, is_routed in zip(records, routed):
        base = [str(c["gallery_id"]) for c in rec["candidates"]]
        fused = fuse_record(rec, s2, k, w, key) if is_routed else None
        if is_routed and fused is None:
            missing += 1
        ranking = fused if fused is not None else base
        flips += int(ranking[0] != base[0])
        out.append(ranking)
    return out, {"routed": int(sum(routed)), "top1_flips": flips, "unscored_routed": missing}
