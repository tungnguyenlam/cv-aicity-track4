"""Shared Stage-1 helpers: candidate files in either layout, exact-rank metrics, and an M3 / M4 evaluation of several
Stage-1 candidate sets ("tiers") that share one reranker cache.

Layouts: ``{"queries": [{"query_id", "caption", "gt_id", "gt_rank", "ids", "s1"}]}`` (``scripts/dump_stage1_cands.py``)
or ``{"records": [{"query_id", "caption", "caption_raw", "candidates": [{"gallery_id", "s1_score"}]}]}``
(``scripts/predict_pab2026.py`` and the fused files of ``scripts/stage1_caption_bridge.py``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_queries(path: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalized queries: query_id, caption (as stored), caption_raw, ids, s1, gt_id, gt_rank (None if unlabeled)."""
    obj = json.loads(Path(path).read_text())
    out = []
    if "records" in obj:
        for r in obj["records"]:
            out.append({
                "query_id": str(r["query_id"]),
                "caption": r["caption"],
                "caption_raw": r.get("caption_raw", r["caption"]),
                "ids": [str(c["gallery_id"]) for c in r["candidates"]],
                "s1": [float(c["s1_score"]) for c in r["candidates"]],
                "gt_id": r.get("gt_gallery_id"),
                "gt_rank": r.get("gt_rank"),
            })
        meta = obj.get("meta", {})
    else:
        for q in obj["queries"]:
            out.append({
                "query_id": str(q["query_id"]),
                "caption": q["caption"],
                "caption_raw": q["caption"],
                "ids": [str(g) for g in q["ids"]],
                "s1": [float(s) for s in q["s1"]],
                "gt_id": q.get("gt_id"),
                "gt_rank": q.get("gt_rank"),
            })
        meta = {k: obj.get(k) for k in ("dataset", "k", "config")}
    return out, meta


def ranks_of(qs: list[dict[str, Any]], orders: list[np.ndarray], n: int) -> np.ndarray:
    """1-based GT rank per query after re-ordering its top ``n`` with ``orders[i]`` (indices into ids[:n])."""
    out = np.zeros(len(qs), dtype=np.int64)
    for i, (q, o) in enumerate(zip(qs, orders)):
        head = q["ids"][:n]
        if q["gt_id"] in head:
            out[i] = int(np.where(o == head.index(q["gt_id"]))[0][0]) + 1
        else:
            out[i] = max(int(q["gt_rank"]), n + 1)
    return out


def metrics(r: np.ndarray) -> dict[str, float]:
    r = r.astype(np.float64)
    m = {"mAP": 100 * np.mean(1 / r)}
    for k in (1, 5, 10, 20, 50):
        m[f"R@{k}"] = 100 * np.mean(r <= k)
    return {k: round(float(v), 2) for k, v in m.items()}


def to_records(qs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalized queries -> the records layout of ``src/rerank/sweep.py`` / ``src/assignment/m4.py``."""
    out = []
    for q in qs:
        r = {"query_id": q["query_id"], "caption": q["caption"], "caption_raw": q["caption_raw"],
             "candidates": [{"gallery_id": g, "s1_score": s} for g, s in zip(q["ids"], q["s1"])]}
        if q["gt_id"] is not None:
            r["gt_gallery_id"], r["gt_rank"] = q["gt_id"], int(q["gt_rank"])
        out.append(r)
    return out


def load_s2(path: str) -> dict[tuple[str, str], dict[str, Any]]:
    """Reranker JSONL cache keyed by (query_id, gallery_id); later lines win; cut lines are skipped."""
    s2 = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        s2[(str(r["query_id"]), str(r["gallery_id"]))] = r
    return s2


def pipeline(args: argparse.Namespace) -> None:
    """M3 / M4 on labeled tiers that share one reranker cache; w for M4 picked on half A, deltas vs the first tier on half B."""
    from src.assignment.m4 import m3_head, m4_rankings
    from src.rerank.fusion import split_halves
    from src.rerank.sweep import apply_config, gt_rank_after

    s2 = load_s2(args.cache)
    tiers = []
    for spec in args.tier:
        name, _, path = spec.partition("=")
        recs = to_records(load_queries(path)[0])
        if args.n_queries:
            recs = recs[: args.n_queries]
        tiers.append((name, recs))
    n = len(tiers[0][1])
    assert all(len(r) == n for _, r in tiers), "tiers must hold the same queries"
    sel, rep = split_halves(n, seed=args.seed)
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(rep), len(rep)) for _ in range(2000)]

    def ranks(recs, rk):
        return np.array([gt_rank_after(r, x) for r, x in zip(recs, rk)])

    rows, ap_ref = [], {}
    for name, recs in tiers:
        rows.append({"tier": name, "method": "Stage 1", "k": "", "w": "", "r": np.array([r["gt_rank"] for r in recs])})
        for k in [int(x) for x in args.ks.split(",")]:
            need = sum(1 for r in recs for c in r["candidates"][:k] if (r["query_id"], c["gallery_id"]) not in s2)
            if need:
                raise SystemExit(f"[{name}] {need} top-{k} pairs are not in {args.cache}; score them first")
            rk, _ = apply_config(recs, s2, [True] * n, k, args.w_m3)
            rows.append({"tier": name, "method": "M3", "k": k, "w": args.w_m3, "r": ranks(recs, rk)})
            best = None
            for w in [float(x) for x in args.ws_m4.split(",")]:
                heads = [m3_head(r, s2, k, w) for r in recs]
                rk4, _ = m4_rankings(recs, s2, k, w, args.k_assign, "fused", args.temp, args.slack, True, heads=heads)
                rr = ranks(recs, rk4)
                a = float(np.mean(1 / rr[sel]))
                if best is None or a > best[0]:
                    best = (a, w, rr)
            rows.append({"tier": name, "method": "M4", "k": k, "w": best[1], "r": best[2]})
    lines = [f"Pipeline on {n} q (half A {len(sel)} picks M4 w from {args.ws_m4}; half B {len(rep)} reports; seed {args.seed})",
             f"cache: {args.cache} ({len(s2)} pairs)", "",
             "| tier | method | K | w | A mAP | B mAP | B R@1 | B R@5 | B R@10 | all mAP | B dmAP vs first tier [95% CI] |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        r = row["r"].astype(np.float64)
        a, b, al = metrics(r[sel]), metrics(r[rep]), metrics(r)
        key = (row["method"], row["k"])
        ap = 1 / r[rep]
        if key not in ap_ref:
            ap_ref[key] = ap
            delta = ""
        else:
            d = ap - ap_ref[key]
            bs = np.array([d[i].mean() for i in boot])
            delta = f"{100 * d.mean():+.2f} [{100 * np.percentile(bs, 2.5):+.2f}, {100 * np.percentile(bs, 97.5):+.2f}]"
        row.update({"A": a, "B": b, "all": al, "delta_B": delta})
        lines.append(f"| {row['tier']} | {row['method']} | {row['k']} | {row['w']} | {a['mAP']} | {b['mAP']} | {b['R@1']} | "
                     f"{b['R@5']} | {b['R@10']} | {al['mAP']} | {delta} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(
            [{k: v for k, v in row.items() if k != "r"} for row in rows], indent=1))
