#!/usr/bin/env python3
"""Compare rerankers (base and fine-tuned) as M3 on a Stage-1 candidate file.

For every model: score the top-``--k`` candidates of each query (resumable JSONL cache per model), then fuse
``z(rerank) + w_s1 * z(s1)`` for each K in ``--ks``. ``w_s1`` is chosen on half A of the queries and reported
on half B (same split as the Colab notebooks), plus the fixed M3 weight 0.15 and the reranker alone.

  python scripts/eval_reranker.py --cands runs/cands/cands_ucc_n1500_k50.json --dataset ucc \
      --pab-root data/PAB2025 --models base=Qwen/Qwen3-VL-Reranker-2B,ft=runs/m3ft_r16/adapter_final \
      --cache-dir runs/m3ft_r16/eval_ucc --report runs/m3ft_r16/eval_ucc/report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.rerank.aspect import BatchedPointwiseScorer, score_aspect  # noqa: E402
from src.rerank.finetune import ImageStore, load_reranker  # noqa: E402
from src.rerank.fusion import (  # noqa: E402
    cache_matrix,
    evaluate_order,
    field_matrix,
    fuse,
    gt_arrays,
    load_cands,
    order_from_scores,
    split_halves,
)
from src.rerank.qwen_reranker import (  # noqa: E402
    DEFAULT_RERANK_INSTRUCT,
    DEFAULT_RERANKER_MODEL_ID,
    DirImageResolver,
    RerankScoreCache,
)

W_GRID = (0.0, 0.1, 0.15, 0.25, 0.35)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush = True)


def m3_rows(queries: list[dict], cache: RerankScoreCache, ks: list[int], name: str) -> list[dict]:
    """One row per K: w_s1 picked on half A, metrics on A, B and all queries."""
    sel, rep = split_halves(len(queries), seed = 0)
    rows = []
    for k in ks:
        qk = [{**q, "ids": q["ids"][:k], "s1": q["s1"][:k]} for q in queries]
        pos, rank = gt_arrays(qk)
        mats = {"r": cache_matrix(qk, cache), "s1": field_matrix(qk, "s1")}
        res = {}
        for w in W_GRID:
            order = order_from_scores(fuse(mats, {"r": 1.0, "s1": w}))
            res[w] = {part: evaluate_order(order, pos, rank, idx) for part, idx in (("A", sel), ("B", rep), ("all", None))}
        best = max(W_GRID, key = lambda w: res[w]["A"]["mAP"])
        rows.append({
            "model": name, "K": k, "GT_in_K_%": round(100.0 * float(np.mean(rank <= k)), 2), "w_s1": best,
            "A_mAP": res[best]["A"]["mAP"], "B_mAP": res[best]["B"]["mAP"], "B_R@1": res[best]["B"]["R@1"],
            "B_R@5": res[best]["B"]["R@5"], "B_R@10": res[best]["B"]["R@10"],
            "all_mAP_w0.15": res[0.15]["all"]["mAP"], "all_R@1_w0.15": res[0.15]["all"]["R@1"],
            "all_mAP_rerank_only": res[0.0]["all"]["mAP"],
        })
    return rows


def stage1_rows(queries: list[dict]) -> dict:
    pos, rank = gt_arrays(queries)
    order = np.tile(np.arange(len(queries[0]["ids"])), (len(queries), 1))
    sel, rep = split_halves(len(queries), seed = 0)
    return {"A": evaluate_order(order, pos, rank, sel), "B": evaluate_order(order, pos, rank, rep),
            "all": evaluate_order(order, pos, rank)}


def main() -> None:
    p = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cands", required = True, help = "candidate file from scripts/dump_stage1_cands.py")
    p.add_argument("--dataset", required = True, choices = ["ucc", "val_syn_18x"])
    p.add_argument("--pab-root", default = "data/PAB2025")
    p.add_argument("--val-tar-dir", default = "data/tars/val")
    p.add_argument("--models", required = True, help = "name=path,... (hub id, merged dir or adapter dir)")
    p.add_argument("--base-model-id", default = DEFAULT_RERANKER_MODEL_ID)
    p.add_argument("--instruct", default = DEFAULT_RERANK_INSTRUCT)
    p.add_argument("--k", type = int, default = 50, help = "candidates scored per query")
    p.add_argument("--ks", default = "10,20,30,50")
    p.add_argument("--n-queries", type = int, default = 0)
    p.add_argument("--cache-dir", required = True)
    p.add_argument("--report", default = None)
    p.add_argument("--batch", type = int, default = 32)
    p.add_argument("--max-side", type = int, default = 384)
    p.add_argument("--workers", type = int, default = 8)
    args = p.parse_args()

    data = load_cands(args.cands, n_queries = args.n_queries or None, k = args.k)
    queries = data["queries"]
    k = data["k"]
    ks = sorted({x for x in (int(s) for s in args.ks.split(",")) if x <= k} | {k})
    log(f"{args.dataset}: {len(queries)} queries, top-{k}, ks {ks}")
    if args.dataset == "ucc":
        resolver = DirImageResolver(args.pab_root)
    else:
        store = ImageStore.from_tars(args.val_tar_dir)
        resolver = store.read_bytes

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents = True, exist_ok = True)
    report = {"cands": args.cands, "dataset": args.dataset, "n_queries": len(queries), "k": k,
              "instruct": args.instruct, "max_side": args.max_side, "stage1": stage1_rows(queries), "models": {},
              "table": []}
    for spec in args.models.split(","):
        name, path = spec.split("=", 1)
        cache = RerankScoreCache(cache_dir / f"rerank_{name}_ms{args.max_side}.jsonl")
        todo = sum(not cache.has(str(q["query_id"]), str(g)) for q in queries for g in q["ids"])
        if todo:
            log(f"[{name}] scoring {todo} pairs with {path}")
            rr = load_reranker(path, args.base_model_id, "cuda" if torch.cuda.is_available() else "cpu",
                               args.max_side, args.instruct)
            stats = score_aspect(BatchedPointwiseScorer(rr), queries, "full", cache, resolver, k = k,
                                 batch_size = args.batch, max_side = args.max_side, workers = args.workers,
                                 instruct = args.instruct)
            report["models"][name] = {"path": path, **stats}
            del rr
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        else:
            report["models"][name] = {"path": path, "new_pairs": 0}
        report["table"] += m3_rows(queries, cache, ks, name)

    s1 = report["stage1"]
    log(f"stage 1 (M2): A mAP {s1['A']['mAP']}  B mAP {s1['B']['mAP']}  all mAP {s1['all']['mAP']}")
    cols = list(report["table"][0])
    print("  ".join(f"{c:>12}" for c in cols))
    for row in report["table"]:
        print("  ".join(f"{str(row[c]):>12}" for c in cols))
    if args.report:
        Path(args.report).parent.mkdir(parents = True, exist_ok = True)
        Path(args.report).write_text(json.dumps(report, indent = 2))
        log(f"wrote {args.report}")


if __name__ == "__main__":
    main()
