"""M4 = M3 (Stage-1 + Stage-2 fusion) followed by batch CH-SIA re-assignment of each query's top-1.

Per query, the M3 fused order over the top ``k`` candidates is kept; CH-SIA picks one gallery item per query from
its top ``k_assign`` under a soft-injective constraint, that item moves to rank 1, and the rest keep the M3 order.
Assignment can use a different score scale than the ranking (``assign_score``):

- ``fused``: the per-query z-score blend used by M3 (not comparable across queries).
- ``logit`` / ``prob``: raw reranker yes-no logit / probability (comparable across queries).
- ``s1``: Stage-1 cosine (M2 + CH-SIA ablation, no reranker).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.assignment.chsia import solve_chsia_candidates

ASSIGN_SCORES = ("fused", "logit", "prob", "s1")


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6)


def m3_head(
    rec: Mapping[str, Any],
    s2: Mapping[tuple[str, str], Mapping[str, Any]],
    k: int,
    w: float,
) -> tuple[list[str], dict[str, np.ndarray]] | None:
    """M3 order of the top-``k`` candidates plus aligned score arrays, or ``None`` if a pair is unscored."""
    head = rec["candidates"][:k]
    qid = str(rec["query_id"])
    logit, prob = [], []
    for c in head:
        e = s2.get((qid, str(c["gallery_id"])))
        if e is None or e.get("logit") is None:
            return None
        logit.append(float(e["logit"]))
        prob.append(float(e.get("prob", 1.0 / (1.0 + np.exp(-float(e["logit"]))))))
    s1 = np.array([float(c["s1_score"]) for c in head])
    lg, pr = np.array(logit), np.array(prob)
    fused = w * _z(lg) + (1.0 - w) * _z(s1)
    order = sorted(range(len(head)), key=lambda i: (-fused[i], -s1[i], i))
    ids = [str(head[i]["gallery_id"]) for i in order]
    o = np.array(order)
    return ids, {"fused": fused[o], "logit": lg[o], "prob": pr[o], "s1": s1[o]}


def m4_rankings(
    records: Sequence[Mapping[str, Any]],
    s2: Mapping[tuple[str, str], Mapping[str, Any]],
    k: int,
    w: float,
    k_assign: int,
    assign_score: str = "logit",
    temp: float = 1.0,
    slack_base: float = 0.5,
    entropy_weighted: bool = True,
    use_stage2: bool = True,
    heads: list[tuple[list[str], dict[str, np.ndarray]] | None] | None = None,
) -> tuple[list[list[str]], dict[str, Any]]:
    """Return per-record final rankings (M3 order with the CH-SIA pick at rank 1) and solver stats.

    ``use_stage2=False`` gives the M2 + CH-SIA ablation (Stage-1 order, ``s1`` scores). ``heads`` optionally
    passes precomputed :func:`m3_head` outputs (one per record, same ``k``/``w``) to speed up sweeps.
    """
    if assign_score not in ASSIGN_SCORES:
        raise ValueError(f"assign_score must be one of {ASSIGN_SCORES}, got {assign_score!r}.")
    if not use_stage2 and assign_score != "s1":
        raise ValueError("use_stage2=False requires assign_score='s1'.")
    ka = min(k_assign, k)
    gid_to_int: dict[str, int] = {}
    m3: list[list[str]] = []
    cand_idx = np.zeros((len(records), ka), dtype=np.int64)
    cand_sc = np.zeros((len(records), ka), dtype=np.float64)
    missing = 0
    for i, rec in enumerate(records):
        base = [str(c["gallery_id"]) for c in rec["candidates"]]
        out = (heads[i] if heads is not None else m3_head(rec, s2, k, w)) if use_stage2 else None
        if out is None:
            missing += int(use_stage2)
            head = rec["candidates"][:k]
            ids = [str(c["gallery_id"]) for c in head]
            sc = {"s1": np.array([float(c["s1_score"]) for c in head])}
            if assign_score != "s1":  # unscored record: put Stage-1 on the assignment scale's z-units
                sc[assign_score] = _z(sc["s1"])
        else:
            ids, sc = out
        ranking = ids + base[len(ids):]
        m3.append(ranking)
        for j in range(ka):
            cand_idx[i, j] = gid_to_int.setdefault(ids[j], len(gid_to_int))
            cand_sc[i, j] = sc[assign_score][j]
    int_to_gid = {v: g for g, v in gid_to_int.items()}
    assigned, stats = solve_chsia_candidates(
        cand_idx, cand_sc, temp=temp, entropy_weighted=entropy_weighted, slack_base=slack_base
    )
    final: list[list[str]] = []
    flips = 0
    for ranking, a in zip(m3, assigned.tolist()):
        g = int_to_gid[a]
        flips += int(g != ranking[0])
        final.append([g] + [x for x in ranking if x != g])
    stats.update({"chsia_flips": flips, "unscored": missing})
    return final, stats
