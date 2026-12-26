"""Confidence-routed deeper reranking: rerank Stage-1 ranks ``k+1..depth`` only for the queries whose top-``k`` looks
like a Stage-1 miss, then run M3 / CH-SIA with a per-query depth.

Motivation (2026-12-26): after the zoom submission (93.80) our R@1 matches leaderboard ranks 11-13 but R@5 is 97.3 vs ~99,
and R@10 is barely above R@5, so ~2 % of PAB2026 queries have the GT far down: most likely outside the reranked top-50.
On ucc, M2 puts the GT at ranks 51-100 for 2.1 % of queries. Reranking 100 for everyone doubles the cost and adds
distractors to every query; instead, a label-free "unsure" score picks the queries to deepen. On ucc (base reranker,
top-50) the GT is outside the top-50 when the best reranker logit is low (AUROC 0.86) or the Stage-1 scores are flat
between rank 1 and rank 50 (AUROC 0.86).

    # 1) candidates to depth 100: the first k exactly as in the reranked file, then the deeper file's next ids
    python scripts/deep_rerank.py extend --base cands_k50.json --deep cands_k200.json --depth 100 --out cands_d100.json
    # 2) pairs to score (records file for `person_zoom.py score --view base`): ranks k+1..depth of the routed queries
    #    that are in none of the given caches
    python scripts/deep_rerank.py todo --cands cands_d100.json --cache base.jsonl --signal maxlg --frac 0.3 --out todo.json
    # 3) after scoring: deep pairs that reach the top-10 by base logit, for the zoomed view (`--view full`)
    python scripts/deep_rerank.py view-todo --cands cands_d100.json --cache base.jsonl+deep.jsonl --view-cache view.jsonl \\
        --out view_todo.json
    # 4) labeled: signal x routed fraction x w (picked on half A), half B vs no routing with a bootstrap CI
    python scripts/deep_rerank.py eval --cands cands_d100.json --cache base.jsonl+deep.jsonl --view-cache view.jsonl \\
        --lam 0.5 --group ucc_video --out eval_deep.md
    # 5) PAB2026 submission (M4 with per-query depth)
    python scripts/deep_rerank.py export --cands cands_d100.json --cache base.jsonl+deep.jsonl --view-cache view.jsonl \\
        --lam 0.5 --signal maxlg --frac 0.3 --w 0.8 --query-index data/audit/query_index.txt --out-dir runs/sub_deep

Routing uses only the plain (unblended) logits of the top ``k`` and the Stage-1 scores, so it is computed before any deep
pair is scored. ``--frac`` is the routed fraction of the queries (rank-based, so it transfers across logit scales).
Caches are ``+``-separated lists; later files win.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.retrieval.stage1_fusion import load_queries, load_s2, metrics, to_records  # noqa: E402

SIGNALS = ("maxlg", "s1gap", "both")


def load_caches(spec: str | None) -> dict:
    s2: dict = {}
    for p in (spec or "").split("+"):
        if p:
            s2.update(load_s2(p))
    return s2


def unsure(recs: list[dict], s2: dict, k: int, signal: str) -> np.ndarray:
    """Per-query unsure score (higher = more likely a Stage-1 miss) from the top-``k`` plain logits and Stage-1 scores."""
    from scipy.stats import rankdata

    maxlg, s1gap = np.zeros(len(recs)), np.zeros(len(recs))
    for i, r in enumerate(recs):
        head = r["candidates"][:k]
        lg = [s2.get((r["query_id"], c["gallery_id"]), {}).get("logit") for c in head]
        if any(v is None for v in lg):
            raise SystemExit(f"query {r['query_id']}: top-{k} pairs unscored in the plain cache")
        maxlg[i] = max(lg)
        s1gap[i] = head[0]["s1_score"] - head[-1]["s1_score"]
    if signal == "maxlg":
        return -maxlg
    if signal == "s1gap":
        return -s1gap
    # both: mean of the two rank percentiles
    return (rankdata(-maxlg) + rankdata(-s1gap)) / (2 * len(recs))


def routed(recs: list[dict], s2: dict, k: int, signal: str, frac: float) -> set[str]:
    """Query ids of the ``frac`` most unsure queries (ties broken by file order)."""
    n = math.ceil(frac * len(recs) - 1e-9)
    if n <= 0:
        return set()
    u = unsure(recs, s2, k, signal)
    order = sorted(range(len(recs)), key=lambda i: (-u[i], i))
    return {recs[i]["query_id"] for i in order[:n]}


def write_records(path: str, recs: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"records": recs}))


def depths(recs: list[dict], sel: set[str], k: int, depth: int) -> list[int]:
    return [min(depth, len(r["candidates"])) if r["query_id"] in sel else min(k, len(r["candidates"])) for r in recs]


# ----------------------------------------------------------------------------- extend / todo


def extend(args: argparse.Namespace) -> None:
    raw = json.loads(Path(args.base).read_text())
    base, _ = load_queries(args.base)
    deep = {q["query_id"]: q for q in load_queries(args.deep)[0]}
    src = {str(r["query_id"]): r for r in raw["records"]} if "records" in raw else {}
    out, added, lost = [], 0, 0
    for q in base:
        d = deep[q["query_id"]]
        ids, s1 = list(q["ids"]), list(q["s1"])
        seen = set(ids)
        for g, s in zip(d["ids"], d["s1"]):
            if len(ids) >= args.depth:
                break
            if g not in seen:
                ids.append(g)
                s1.append(s)
                seen.add(g)
        added += len(ids) - len(q["ids"])
        # keep the extra fields of a records file (PAB2026), replace the candidates
        rec = {k: v for k, v in src.get(q["query_id"], {}).items() if k not in ("candidates", "gt_gallery_id", "gt_rank")}
        rec.update({"query_id": q["query_id"], "caption": q["caption"], "caption_raw": q["caption_raw"],
                    "candidates": [{"gallery_id": g, "s1_score": s} for g, s in zip(ids, s1)]})
        if q["gt_id"] is not None:
            gt = q["gt_id"]
            # GT beyond the extended list: its full-gallery Stage-1 rank from the deeper file
            rec["gt_gallery_id"] = gt
            rec["gt_rank"] = ids.index(gt) + 1 if gt in ids else max(int(d["gt_rank"]), len(ids) + 1)
            lost += int(gt in d["ids"][: args.depth] and gt not in ids)
        out.append(rec)
    obj = {"records": out, "meta": {"base": args.base, "deep": args.deep, "depth": args.depth}}
    Path(args.out).write_text(json.dumps(obj))
    n_gt = sum(1 for r in out if "gt_gallery_id" in r)
    msg = f"{len(out)} queries, {added} candidates appended (depth {args.depth})"
    if n_gt:
        ins = sum(1 for r in out if "gt_gallery_id" in r and r["gt_rank"] <= len(r["candidates"]))
        msg += f"; GT within the list for {ins}/{n_gt}; {lost} GT dropped by the merge"
    print(msg)


def todo(args: argparse.Namespace) -> None:
    recs = to_records(load_queries(args.cands)[0])
    plain = load_caches(args.cache)
    sel = routed(recs, plain, args.k, args.signal, args.frac)
    s2 = {**plain, **load_caches(args.prior)}
    deep = [(r, r["candidates"][args.k: args.depth]) for r in recs if r["query_id"] in sel]
    n = sum(len(c) for _, c in deep)
    # only pairs missing from every given cache: sharded scorers then split one fixed list (safe to resume)
    out = [{**r, "candidates": [c for c in cs if (r["query_id"], c["gallery_id"]) not in s2]} for r, cs in deep]
    out = [r for r in out if r["candidates"]]
    write_records(args.out, out)
    todo_n = sum(len(r["candidates"]) for r in out)
    print(f"routed {len(sel)}/{len(recs)} queries ({args.signal}, frac {args.frac}): {n} deep pairs, {todo_n} still to score")


def view_todo(args: argparse.Namespace) -> None:
    """Deep pairs (rank > k) whose plain logit is in the query's top ``--top`` and that have no zoomed-view logit yet."""
    recs = to_records(load_queries(args.cands)[0])
    s2, view = load_caches(args.cache), load_caches(args.view_cache)
    out = []
    for r in recs:
        head = r["candidates"][: args.depth]
        lg = [s2.get((r["query_id"], c["gallery_id"]), {}).get("logit") for c in head]
        if any(v is None for v in lg[args.k:]) or len(head) <= args.k:
            continue  # query not deepened
        top = np.argsort(-np.array(lg, dtype=np.float64), kind="stable")[: args.top]
        keep = [head[i] for i in sorted(top) if i >= args.k and (r["query_id"], head[i]["gallery_id"]) not in view]
        if keep:
            out.append({**r, "candidates": keep})
    write_records(args.out, out)
    print(f"{sum(len(r['candidates']) for r in out)} deep pairs in a top-{args.top} without a view logit ({len(out)} queries)")


# ----------------------------------------------------------------------------- eval / export


def blended(s2: dict, view: dict, lam: float) -> dict:
    """Plain cache with logit = lam * plain + (1 - lam) * view where a view logit exists (as person_zoom.py blend)."""
    if lam >= 1 or not view:
        return s2
    out = dict(s2)
    for key, v in view.items():
        e = s2.get(key)
        if e is not None:
            x = lam * float(e["logit"]) + (1 - lam) * float(v["logit"])
            out[key] = {**e, "logit": x, "prob": float(1 / (1 + np.exp(-x)))}
    return out


def rankings(recs: list[dict], sb: dict, kq: list[int], w: float, k: int, args: argparse.Namespace) -> tuple[list, list]:
    """M3 and M4 rankings with a per-query reranked depth ``kq``."""
    from src.assignment.m4 import m3_head, m4_rankings

    heads = [m3_head(r, sb, d, w) for r, d in zip(recs, kq)]
    miss = [r["query_id"] for r, h in zip(recs, heads) if h is None]
    if miss:
        raise SystemExit(f"{len(miss)} queries have unscored pairs within their depth (e.g. {miss[:3]})")
    m3 = []
    for r, (ids, _) in zip(recs, heads):
        got = set(ids)
        m3.append(ids + [c["gallery_id"] for c in r["candidates"] if c["gallery_id"] not in got])
    m4, st = m4_rankings(recs, sb, k, w, args.k_assign, "fused", args.temp, args.slack, True, heads=heads)
    return m3, m4


def group_rank(rec: dict, ranking: list[str], key) -> int:
    v, seen = key(rec["gt_gallery_id"]), []
    for g in ranking:
        if key(g) == v:
            return len(seen) + 1
        if key(g) not in seen:
            seen.append(key(g))
    return len(seen) + 1 + max(0, int(rec["gt_rank"]) - len(ranking))


def evaluate(args: argparse.Namespace) -> None:
    from src.rerank.fusion import split_halves
    from src.rerank.sweep import gt_rank_after

    recs = to_records(load_queries(args.cands)[0])
    plain = load_caches(args.cache)
    sb = blended(plain, load_caches(args.view_cache), args.lam)
    n = len(recs)
    sel, rep = split_halves(n, seed=args.seed)
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(rep), len(rep)) for _ in range(2000)]
    vkey = (lambda g: g.rsplit("_", 1)[0]) if args.group == "ucc_video" else None
    ws = [float(x) for x in args.ws.split(",")]
    fracs = [float(x) for x in args.fracs.split(",")]
    gtr = np.array([int(r["gt_rank"]) for r in recs])
    deep_gt = (gtr > args.k) & (gtr <= args.depth)
    lines = [f"Deep rerank: {n} q; depth {args.k} -> {args.depth} for the routed queries; lam {args.lam} (zoomed view); "
             f"Stage-1 GT rank in {args.k + 1}-{args.depth} for {deep_gt.sum()} q ({deep_gt[rep].sum()} in half B); "
             f"w picked on half A from {args.ws}", "",
             "| stage | signal | frac | routed | GT-deep routed | w | A mAP | B mAP | B R@1 | B R@5 | B R@10 | "
             "B dmAP vs frac 0 [95% CI] |" + (" B video mAP | B video dmAP [95% CI] |" if vkey else ""),
             "|---|---|---|---|---|---|---|---|---|---|---|---|" + ("---|---|" if vkey else "")]
    rows, ref = [], {}
    configs = [("-", 0.0)] + [(s, f) for s in args.signals.split(",") for f in fracs if f > 0]
    for signal, frac in configs:
        rs = routed(recs, plain, args.k, signal, frac) if frac > 0 else set()
        kq = depths(recs, rs, args.k, args.depth)
        hit = int(sum(1 for r, d in zip(recs, deep_gt) if d and r["query_id"] in rs))
        best = {}
        for w in ws:
            m3, m4 = rankings(recs, sb, kq, w, args.k, args)
            for stage, rk in (("M3", m3), ("M4", m4)):
                rr = np.array([gt_rank_after(r, x) for r, x in zip(recs, rk)])
                if stage not in best or np.mean(1 / rr[sel]) > np.mean(1 / best[stage][1][sel]):
                    best[stage] = (w, rr, rk)
        for stage in ("M3", "M4"):
            w, rr, rk = best[stage]
            vr = np.array([group_rank(r, x, vkey) for r, x in zip(recs, rk)]) if vkey else None
            if stage not in ref:
                ref[stage] = (rr, vr)
            r0, v0 = ref[stage]
            d = 1 / rr[rep] - 1 / r0[rep]
            ci = np.percentile([d[i].mean() for i in boot], [2.5, 97.5]) * 100
            b, a = metrics(rr[rep]), metrics(rr[sel])
            line = (f"| {stage} | {signal} | {frac} | {len(rs)} | {hit}/{int(deep_gt.sum())} | {w} | {a['mAP']} | {b['mAP']} | "
                    f"{b['R@1']} | {b['R@5']} | {b['R@10']} | {100 * d.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] |")
            row = {"stage": stage, "signal": signal, "frac": frac, "routed": len(rs), "deep_gt_routed": hit, "w": w,
                   "A": a, "B": b, "dB": round(100 * d.mean(), 2), "ci": [round(float(ci[0]), 2), round(float(ci[1]), 2)]}
            if vkey:
                dv = 1 / vr[rep] - 1 / v0[rep]
                civ = np.percentile([dv[i].mean() for i in boot], [2.5, 97.5]) * 100
                line += f" {metrics(vr[rep])['mAP']} | {100 * dv.mean():+.2f} [{civ[0]:+.2f}, {civ[1]:+.2f}] |"
                row["B_video"] = metrics(vr[rep])
                row["dB_video"], row["ci_video"] = round(100 * dv.mean(), 2), [round(float(civ[0]), 2), round(float(civ[1]), 2)]
            lines.append(line)
            rows.append(row)
    picks = []
    for stage in ("M3", "M4"):
        b = max([r for r in rows if r["stage"] == stage], key=lambda r: r["A"]["mAP"])
        picks.append(f"{stage}: {b['signal']} frac {b['frac']}, w {b['w']} -> B {b['B']['mAP']} ({b['dB']:+.2f} {b['ci']})")
    lines += ["", "Picked on half A: " + "; ".join(picks)]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(rows, indent=1))


def export(args: argparse.Namespace) -> None:
    from src.eval.submission import export_submission, validate_submission

    recs = to_records(load_queries(args.cands)[0])
    plain = load_caches(args.cache)
    sb = blended(plain, load_caches(args.view_cache), args.lam)
    rs = routed(recs, plain, args.k, args.signal, args.frac)
    _, m4 = rankings(recs, sb, depths(recs, rs, args.k, args.depth), args.w, args.k, args)
    _, m4_ref = rankings(recs, sb, depths(recs, set(), args.k, args.depth), args.w, args.k, args)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _, zp = export_submission({r["query_id"]: x for r, x in zip(recs, m4)}, args.query_index, out, topk=10)
    report: dict[str, Any] = validate_submission(zp, args.query_index)
    report["unique_top1"] = len({x[0] for x in m4})
    report["routed"] = len(rs)
    report["top1_changed_vs_no_routing"] = sum(a[0] != b[0] for a, b in zip(m4, m4_ref))
    report["top10_changed_vs_no_routing"] = sum(a[:10] != b[:10] for a, b in zip(m4, m4_ref))
    report["deep"] = {k: getattr(args, k) for k in ("k", "depth", "signal", "frac", "lam", "w", "k_assign", "temp", "slack",
                                                    "cands", "cache", "view_cache")}
    (out / "predict_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("extend")
    x.add_argument("--base", required=True, help="Candidates the plain cache was scored on (their order is kept).")
    x.add_argument("--deep", required=True, help="Deeper Stage-1 candidates of the same model (either layout).")
    x.add_argument("--depth", type=int, default=100)
    x.add_argument("--out", required=True)

    def common(q: argparse.ArgumentParser, route: bool = True) -> None:
        q.add_argument("--cands", required=True, help="Output of extend.")
        q.add_argument("--cache", required=True, help="Plain reranker cache(s), '+'-separated.")
        q.add_argument("--k", type=int, default=50, help="Depth every query is reranked at.")
        q.add_argument("--depth", type=int, default=100, help="Depth of the routed queries.")
        if route:
            q.add_argument("--signal", default="maxlg", choices=SIGNALS)
            q.add_argument("--frac", type=float, default=0.3, help="Routed fraction of the queries.")

    t = sub.add_parser("todo")
    common(t)
    t.add_argument("--out", required=True)
    t.add_argument("--prior", default=None, help="Extra caches ('+') whose pairs count as scored (seed / shard files).")
    v = sub.add_parser("view-todo")
    common(v, route=False)
    v.add_argument("--view-cache", default=None)
    v.add_argument("--top", type=int, default=10)
    v.add_argument("--out", required=True)
    for name in ("eval", "export"):
        e = sub.add_parser(name)
        common(e, route=name == "export")
        e.add_argument("--view-cache", default=None, help="Zoomed-view cache(s); blended with --lam.")
        e.add_argument("--lam", type=float, default=1.0)
        e.add_argument("--k-assign", type=int, default=10)
        e.add_argument("--temp", type=float, default=0.3)
        e.add_argument("--slack", type=float, default=3.0)
        if name == "eval":
            e.add_argument("--signals", default="maxlg,s1gap,both")
            e.add_argument("--fracs", default="0.05,0.1,0.2,0.3,0.5,1.0")
            e.add_argument("--ws", default="0.6,0.7,0.75,0.8,0.85,0.9")
            e.add_argument("--group", default=None, help="ucc_video: also report video-level (sibling-free) mAP.")
            e.add_argument("--seed", type=int, default=0)
            e.add_argument("--out", default=None)
        else:
            e.add_argument("--w", type=float, required=True)
            e.add_argument("--query-index", default="data/audit/query_index.txt")
            e.add_argument("--out-dir", required=True)
    args = p.parse_args()
    {"extend": extend, "todo": todo, "view-todo": view_todo, "eval": evaluate, "export": export}[args.cmd](args)


if __name__ == "__main__":
    main()
