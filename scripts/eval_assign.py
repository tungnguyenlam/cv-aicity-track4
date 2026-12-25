"""Offline M4 (M3 + CH-SIA) sweep on labeled tiers and PAB2026 export.

Sweep (CPU):
    python scripts/eval_assign.py sweep --tier ucc=runs/eval_stage1/m2/cands_ucc.json:runs/rerank/ucc_ms384.jsonl \\
        --tier val_syn_18x=runs/eval_stage1/m2/cands_val_syn_18x.json:runs/rerank/val_syn_18x_ms384.jsonl \\
        --out runs/assign/sweep
    A tier may list several caches separated by ``+`` (merged; later files win) and an optional query limit
    ``@N`` (first N records), e.g. ``ucc20=cands.json:a.jsonl+b.jsonl@1500``.
Export:
    python scripts/eval_assign.py export --cands runs/sub_m2_b1/cands_pab2026.json \\
        --cache runs/rerank/pab2026_ms768.jsonl --k 20 --w 0.85 --k-assign 5 --assign-score logit \\
        --temp 1.0 --slack 0.5 --out-dir runs/sub_m4
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.assignment.m4 import m3_head, m4_rankings  # noqa: E402
from src.rerank.qwen_reranker import RerankScoreCache  # noqa: E402
from src.rerank.sweep import apply_config, gt_rank_after, rank_metrics  # noqa: E402


def load_cache(spec: str) -> dict:
    s2: dict = {}
    for p in spec.split("+"):
        s2.update(RerankScoreCache(p)._entries)
    return s2


def load_tier(spec: str) -> tuple[str, list[dict], dict]:
    name, _, rest = spec.partition("=")
    rest, _, limit = rest.partition("@")
    cands_path, _, cache_spec = rest.partition(":")
    recs = json.loads(Path(cands_path).read_text())["records"]
    if limit:
        recs = recs[: int(limit)]
    return name, recs, load_cache(cache_spec)


def floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",")]


def ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",")]


def sweep(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in args.tier:
        name, recs, s2 = load_tier(spec)
        ranks = lambda rk: rank_metrics([gt_rank_after(r, x) for r, x in zip(recs, rk)])  # noqa: E731
        base = {"tier": name, "method": "M2", **rank_metrics([int(r["gt_rank"]) for r in recs])}
        rows.append(base)
        print(f"[{name}] {len(recs)} q, {len(s2)} pairs; M2 {base}", flush=True)
        for k, w in itertools.product(ints(args.ks), floats(args.ws)):
            rk, st = apply_config(recs, s2, [True] * len(recs), k, w)
            m3 = {"tier": name, "method": "M3", "k": k, "w": w, **ranks(rk), "unique_top1": len({x[0] for x in rk}),
                  "unscored": st["unscored_routed"]}
            rows.append(m3)
            print(json.dumps(m3), flush=True)
            if st["unscored_routed"]:
                print(f"[{name}] skip M4 at k={k}: {st['unscored_routed']} records unscored", flush=True)
                continue
            heads = [m3_head(r, s2, k, w) for r in recs]
            for ka, score, temp, slack, ew in itertools.product(
                ints(args.k_assign), args.assign_scores.split(","), floats(args.temps), floats(args.slacks),
                [True, False] if args.ew_ablation else [True],
            ):
                if ka > k:
                    continue
                rk4, st4 = m4_rankings(recs, s2, k, w, ka, score, temp, slack, ew, heads=heads)
                row = {"tier": name, "method": "M4", "k": k, "w": w, "k_assign": ka, "score": score, "temp": temp,
                       "slack": slack, "ew": ew, **ranks(rk4), **{x: st4[x] for x in (
                           "unique_top1", "chsia_flips", "slack_used_count", "mean_entropy", "solve_ms")}}
                row["dmAP"] = round(row["mAP"] - m3["mAP"], 2)
                rows.append(row)
                print(json.dumps(row), flush=True)
        # M2 + CH-SIA (no reranker) ablation
        for ka, temp, slack in itertools.product(ints(args.k_assign), floats(args.s1_temps), floats(args.slacks)):
            rk4, st4 = m4_rankings(recs, s2, max(ints(args.ks)), 0.0, ka, "s1", temp, slack, True, use_stage2=False)
            row = {"tier": name, "method": "M2+CHSIA", "k_assign": ka, "score": "s1", "temp": temp, "slack": slack,
                   "ew": True, **ranks(rk4), "unique_top1": st4["unique_top1"], "chsia_flips": st4["chsia_flips"]}
            row["dmAP"] = round(row["mAP"] - base["mAP"], 2)
            rows.append(row)
            print(json.dumps(row), flush=True)
    (out / "sweep.json").write_text(json.dumps(rows, indent=1))
    cols = ["tier", "method", "k", "w", "k_assign", "score", "temp", "slack", "ew", "mAP", "dmAP", "R@1", "R@5",
            "unique_top1", "chsia_flips", "slack_used_count"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    (out / "sweep.md").write_text("\n".join(lines) + "\n")
    for t in dict.fromkeys(r["tier"] for r in rows):
        for meth in ("M4", "M2+CHSIA"):
            tr = [r for r in rows if r["tier"] == t and r["method"] == meth]
            if tr:
                print(f"[{t}] best {meth}: {json.dumps(max(tr, key=lambda r: r['mAP']))}")


def export(args: argparse.Namespace) -> None:
    from src.eval.submission import export_submission, validate_submission

    recs = json.loads(Path(args.cands).read_text())["records"]
    s2 = load_cache(args.cache)
    t0 = time.perf_counter()
    rankings, st = m4_rankings(recs, s2, args.k, args.w, args.k_assign, args.assign_score, args.temp, args.slack,
                               not args.no_ew)
    st["total_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    m3, _ = apply_config(recs, s2, [True] * len(recs), args.k, args.w)
    by_q = {str(r["query_id"]): rk for r, rk in zip(recs, rankings)}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _, zp = export_submission(by_q, args.query_index, out, topk=10)
    report = validate_submission(zp, args.query_index)
    report["unique_top1"] = len({rk[0] for rk in rankings})
    report["m3_unique_top1"] = len({rk[0] for rk in m3})
    report["top1_changed_vs_m3"] = sum(a[0] != b[0] for a, b in zip(rankings, m3))
    report["m4"] = {**st, "k": args.k, "w": args.w, "k_assign": args.k_assign, "assign_score": args.assign_score,
                    "temp": args.temp, "slack": args.slack, "ew": not args.no_ew, "cands": args.cands,
                    "cache": args.cache}
    (out / "predict_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if st["unscored"]:
        sys.exit(f"{st['unscored']} queries have unscored top-{args.k} pairs.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--tier", action="append", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--ks", default="10")
    s.add_argument("--ws", default="0.85")
    s.add_argument("--k-assign", default="2,3,5,10")
    s.add_argument("--assign-scores", default="fused,logit,prob")
    s.add_argument("--temps", default="0.25,1.0")
    s.add_argument("--s1-temps", default="0.01,0.03")
    s.add_argument("--slacks", default="0.0,0.5,2.0")
    s.add_argument("--ew-ablation", action="store_true")
    e = sub.add_parser("export")
    e.add_argument("--cands", required=True)
    e.add_argument("--cache", required=True)
    e.add_argument("--query-index", default="data/audit/query_index.txt")
    e.add_argument("--out-dir", required=True)
    e.add_argument("--k", type=int, default=20)
    e.add_argument("--w", type=float, default=0.85)
    e.add_argument("--k-assign", type=int, default=5)
    e.add_argument("--assign-score", default="logit")
    e.add_argument("--temp", type=float, default=1.0)
    e.add_argument("--slack", type=float, default=0.5)
    e.add_argument("--no-ew", action="store_true")
    args = p.parse_args()
    sweep(args) if args.cmd == "sweep" else export(args)


if __name__ == "__main__":
    main()
