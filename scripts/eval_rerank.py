"""Offline Stage-2 sweep (routing budget x K x blend weight) on labeled tiers, and PAB2026 export (M3).

Sweep (CPU, seconds):
    python scripts/eval_rerank.py sweep --tier val_syn_18x=runs/eval_stage1/m2/cands_val_syn_18x.json:runs/rerank/val.jsonl \\
        --tier ucc=runs/eval_stage1/m2/cands_ucc.json:runs/rerank/ucc.jsonl --out runs/rerank/sweep
Export:
    python scripts/eval_rerank.py export --cands runs/sub_m2_b1/cands_pab2026.json --cache runs/rerank/pab2026.jsonl \\
        --budget 1.0 --k 10 --w 0.85 --out-dir runs/sub_m3

Routing ``router`` = multi-signal router (margin quantile, app/act disagreement, top-1 collision, truncation) capped
at the budget by hardness; ``margin`` = the budget fraction of queries with the smallest Stage-1 margin.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.rerank.qwen_reranker import RerankScoreCache  # noqa: E402
from src.rerank.router import route_candidates  # noqa: E402
from src.rerank.sweep import apply_config, gt_rank_after, rank_metrics  # noqa: E402


def routed_mask(records: list[dict], budget: float, policy: str) -> list[bool]:
    n = len(records)
    if budget >= 1.0:
        return [True] * n
    if budget <= 0.0:
        return [False] * n
    if policy == "margin":
        m = np.array([r["margin"] for r in records])
        keep = set(np.argsort(m, kind="stable")[: int(budget * n)].tolist())
        return [i in keep for i in range(n)]
    routed, _ = route_candidates(records, tau_margin=budget, budget_cap=budget)
    return [bool(r["routed"]) for r in routed]


def load_tier(spec: str) -> tuple[str, list[dict], dict, dict]:
    name, _, rest = spec.partition("=")
    cands_path, _, cache_path = rest.partition(":")
    obj = json.loads(Path(cands_path).read_text())
    cache = RerankScoreCache(cache_path)
    return name, obj["records"], cache._entries, obj.get("meta", {})


def sweep(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budgets = [float(x) for x in args.budgets.split(",")]
    ks = [int(x) for x in args.ks.split(",")]
    ws = [float(x) for x in args.ws.split(",")]
    rows = []
    for spec in args.tier:
        name, recs, s2, meta = load_tier(spec)
        all_scored = all((r["query_id"], c["gallery_id"]) in s2 for r in recs for c in r["candidates"][: max(ks)])
        base = rank_metrics([int(r["gt_rank"]) for r in recs])
        rows.append({"tier": name, "policy": "stage1", "budget": 0.0, "k": 0, "w": 0.0, **base,
                     "routed": 0, "top1_flips": 0})
        print(f"[{name}] {len(recs)} queries, {len(s2)} cached pairs, all top-{max(ks)} scored: {all_scored}; "
              f"stage1 {base}", flush=True)
        for policy in args.policies.split(","):
            for b in budgets:
                mask = routed_mask(recs, b, policy)
                for k in ks:
                    for w in ws:
                        rankings, st = apply_config(recs, s2, mask, k, w, args.key)
                        m = rank_metrics([gt_rank_after(r, rk) for r, rk in zip(recs, rankings)])
                        rows.append({"tier": name, "policy": policy, "budget": b, "k": k, "w": w, **m, **st})
    (out / "sweep.json").write_text(json.dumps(rows, indent=1))
    lines = ["| tier | policy | budget | K | w | mAP | R@1 | R@5 | R@10 | routed | top1 flips |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['tier']} | {r['policy']} | {r['budget']} | {r['k']} | {r['w']} | {r['mAP']:.2f} | "
                     f"{r['R@1']:.2f} | {r['R@5']:.2f} | {r['R@10']:.2f} | {r['routed']} | {r['top1_flips']} |")
    (out / "sweep.md").write_text("\n".join(lines) + "\n")
    # best per tier
    for t in dict.fromkeys(r["tier"] for r in rows):
        tr = [r for r in rows if r["tier"] == t and r["policy"] != "stage1"]
        best = max(tr, key=lambda r: r["mAP"])
        print(f"[{t}] best: {json.dumps(best)}")


def export(args: argparse.Namespace) -> None:
    from src.eval.submission import export_submission, validate_submission

    obj = json.loads(Path(args.cands).read_text())
    recs = obj["records"]
    s2 = RerankScoreCache(args.cache)._entries
    mask = routed_mask(recs, args.budget, args.policy)
    rankings, st = apply_config(recs, s2, mask, args.k, args.w, args.key)
    by_q = {str(r["query_id"]): rk for r, rk in zip(recs, rankings)}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _, zp = export_submission(by_q, args.query_index, out, topk=10)
    report = validate_submission(zp, args.query_index)
    report["unique_top1"] = len({rk[0] for rk in rankings})
    report["rerank"] = {**st, "budget": args.budget, "policy": args.policy, "k": args.k, "w": args.w,
                        "key": args.key, "cands": args.cands, "cache": args.cache}
    (out / "predict_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if st["unscored_routed"]:
        sys.exit(f"{st['unscored_routed']} routed queries have unscored pairs; they kept Stage-1 order.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--tier", action="append", required=True, help="name=cands.json:cache.jsonl")
    s.add_argument("--out", required=True)
    s.add_argument("--budgets", default="0.2,0.35,0.5,0.75,1.0")
    s.add_argument("--policies", default="router,margin")
    s.add_argument("--ks", default="5,10")
    s.add_argument("--ws", default="0.5,0.7,0.85,1.0")
    s.add_argument("--key", default="logit", choices=("logit", "prob"))
    e = sub.add_parser("export")
    e.add_argument("--cands", required=True)
    e.add_argument("--cache", required=True)
    e.add_argument("--query-index", default="data/audit/query_index.txt")
    e.add_argument("--out-dir", required=True)
    e.add_argument("--budget", type=float, default=1.0)
    e.add_argument("--policy", default="router", choices=("router", "margin"))
    e.add_argument("--k", type=int, default=10)
    e.add_argument("--w", type=float, default=1.0)
    e.add_argument("--key", default="logit", choices=("logit", "prob"))
    args = p.parse_args()
    sweep(args) if args.cmd == "sweep" else export(args)


if __name__ == "__main__":
    main()
