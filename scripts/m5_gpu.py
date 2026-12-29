"""M5 GPU stages. Every stage is resumable: finished outputs are skipped, the reranker cache is appended per query.

    m2sims  M2 (SigLIP2 + WiSE-DoRA, beta 1, lowercased, sentence windows) full similarity matrix per dataset
    pool    CPU: pick the M2 / Qwen-embedding fusion weight on ucc selection queries, write top-K pools
    check   real-weights guard: prefix-cached logits vs the M3 code path on a few queries, and pairs/s
    score   rerank pools; jobs run in the given order inside one process (one model load)
    top     CPU: write pool_<ds>@top.json with each query's top-n after the first reranker, for a cheap second pass
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.embed_qwen3vl import load_dataset  # noqa: E402
from scripts.rerank_stage2 import ImageSource, log  # noqa: E402
from src.rerank.caption_lik import CaptionLikelihood  # noqa: E402
from src.rerank.fusion import split_halves  # noqa: E402
from src.rerank.prefix_reranker import build_query_batch, score_query_batch  # noqa: E402
from src.rerank.qwen_reranker import DEFAULT_RERANK_INSTRUCT, QwenVLReranker, RerankScoreCache, gpu_dtype  # noqa: E402
from src.retrieval.pool import build_pool, fuse_sims, gt_ranks  # noqa: E402

N_DEV = 1500  # ucc queries that get reranked (same block as M3/M4 and the K50 study)


def m2sims(a: argparse.Namespace) -> None:
    from scripts.eval_stage1 import Encoder, TextCache, encode_gallery, gallery_matrix, make_encode_fn
    from src.retrieval.long_query import compute_long_query_sims

    out = Path(a.out_dir)
    todo = [d for d in a.datasets.split(",") if not (out / f"m2_{d}.npy").is_file()]
    if not todo:
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    enc = Encoder(a.siglip, a.checkpoint, dev, getattr(torch, gpu_dtype()) if dev.type == "cuda" else torch.float32)
    for name in todo:
        ds = load_dataset(name, Path(a.data))
        src = ImageSource(ds["images"])
        if a.limit:
            ds["gids"], ds["caps"] = ds["gids"][: a.limit], ds["caps"][: a.limit]
        items = [("zip", str(src.path), src.index[g]) if src.kind == "zip" else ("file", src.index[g]) for g in ds["gids"]]
        G = gallery_matrix(encode_gallery(enc, items, out / f"m2_img_{name}.npz", a.bs, a.workers, 384), True)
        sims = compute_long_query_sims([c.lower() for c in ds["caps"]], G, enc.tokenizer,
                                       make_encode_fn(TextCache(enc), 1.0), mode="sentence_window_score_mean_max")
        np.save(out / f"m2_{name}.npy", sims.astype(np.float32))
        log(f"m2 sims {name}: {sims.shape}")


def load_sims(out: Path, name: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    e = np.load(out / f"emb_{name}.npz")
    q = e["qwen"] if "qwen" in e else e["q"].astype(np.float32) @ e["g"].astype(np.float32).T
    return {"m2": np.load(out / f"m2_{name}.npy"), "qwen": q}, e["qids"], e["gids"]


def pool(a: argparse.Namespace) -> None:
    out, data = Path(a.out_dir), Path(a.data)
    sims, qids, gids = load_sims(out, "ucc")
    ds = load_dataset("ucc", data)
    gt = np.arange(len(gids))
    # selection never sees the report half of the reranked block
    report = set(split_halves(N_DEV)[1].tolist())
    sel = np.array([i for i in range(len(qids)) if i not in report])
    rows = []
    for w in np.round(np.arange(0.0, 1.01, 0.1), 2):
        r = gt_ranks(fuse_sims({k: v[sel] for k, v in sims.items()}, {"m2": 1 - w, "qwen": w}), gt[sel])
        rows.append({"w_qwen": float(w), "mAP": float(100 * np.mean(1 / r)),
                     **{f"R@{k}": float(100 * np.mean(r <= k)) for k in (1, 10, 50)}})
        log(json.dumps(rows[-1]))
    best = max(rows, key=lambda x: x["mAP"])["w_qwen"]
    log(f"selected w_qwen={best}")
    (out / "pool_select.json").write_text(json.dumps({"rows": rows, "w_qwen": best}, indent=1))
    weights = {"m2": 1 - best, "qwen": best}
    recs = build_pool({k: v[:N_DEV] for k, v in sims.items()}, weights, qids[:N_DEV], ds["caps"][:N_DEV], gids, a.k,
                      gt[:N_DEV])
    (out / "pool_ucc.json").write_text(json.dumps({"meta": {"w_qwen": best, "k": a.k}, "records": recs}))
    if (out / "emb_pab2026.npz").is_file():
        sims, qids, gids = load_sims(out, "pab2026")
        recs = build_pool(sims, weights, qids, load_dataset("pab2026", data)["caps"], gids, a.k)
        (out / "pool_pab2026.json").write_text(json.dumps({"meta": {"w_qwen": best, "k": a.k}, "records": recs}))
    log("pools written")


class QueryBatches(Dataset):
    """One item = one query with its unscored candidates, fully preprocessed in a worker."""

    def __init__(self, todo: list[tuple[str, str, list[str]]], source: ImageSource, build) -> None:
        self.todo, self.source, self.build = todo, source, build

    def __len__(self) -> int:
        return len(self.todo)

    def __getitem__(self, i: int):
        q, cap, gids = self.todo[i]
        return q, gids, self.build(cap, [self.source(g) for g in gids])


def make_reranker(model: str, max_side: int, dev: str | None = None, instruct: str | None = None,
                  upscale: bool = False) -> QwenVLReranker:
    return QwenVLReranker(model_id=model, dtype=gpu_dtype(), device=dev, max_side=max_side,
                          instruct=instruct or DEFAULT_RERANK_INSTRUCT, upscale=upscale)


def check(a: argparse.Namespace) -> None:
    recs = json.loads((Path(a.out_dir) / f"pool_{a.datasets}.json").read_text())["records"]
    recs = recs[:: max(1, len(recs) // a.limit)][: a.limit]
    src = ImageSource(load_dataset(a.datasets, Path(a.data))["images"])
    rr = make_reranker(a.model, a.max_side)
    diffs = []
    for r in recs:
        ims = [src(c["gallery_id"]) for c in r["candidates"][:16]]
        x = np.array([e["logit"] for e in rr.score_batch([r["caption_raw"]] * len(ims), ims)])
        y = np.array([e["logit"] for e in score_query_batch(rr, build_query_batch(rr, r["caption_raw"], ims))])
        diffs.append(np.abs(x - y))
        log(f"q={r['query_id']} max|diff|={diffs[-1].max():.3f} spread={x.std():.2f} same top1={x.argmax() == y.argmax()}")
    d = np.concatenate(diffs)
    log(f"CHECK mean|diff|={d.mean():.4f} max={d.max():.4f}")
    if d.mean() > 0.15:
        sys.exit("prefix-cached logits do not match the reference path")


def top(a: argparse.Namespace) -> None:
    from src.rerank.m5 import rank_all, score_matrices

    out = Path(a.out_dir)
    cfg = json.loads((out / "m5_config.json").read_text())["cfg"]
    for name in a.datasets.split(","):
        recs = json.loads((out / f"pool_{name}.json").read_text())["records"]
        mats = score_matrices(recs, {"rr8": RerankScoreCache(out / f"rr8_{name}.jsonl")._entries}, a.k)
        ids = [[c["gallery_id"] for c in r["candidates"][: a.k]] for r in recs]
        order = rank_all(mats, ids, {"w": cfg["w"], "weights": {"rr8": 1.0}})
        for r, o in zip(recs, order):
            r["candidates"] = [r["candidates"][j] for j in o[: a.n_top]]
        (out / f"pool_{name}@top.json").write_text(json.dumps({"meta": {"n": a.n_top}, "records": recs}))
        log(f"pool_{name}@top.json: top-{a.n_top} of {len(recs)} queries")


def score(a: argparse.Namespace) -> None:
    rr = None
    for job in a.job:  # dataset:cache:k:max_side, "768u" = also upscale smaller images to 768
        name, cache_path, k, side = job.split(":")  # "ucc@top" reads pool_ucc@top.json, images of ucc
        up, side = side.endswith("u"), int(side.rstrip("u"))
        recs = json.loads((Path(a.out_dir) / f"pool_{name}.json").read_text())["records"]
        if a.limit:
            recs = recs[: a.limit]
        cache = RerankScoreCache(cache_path)
        todo = []
        for r in recs:
            g = [c["gallery_id"] for c in r["candidates"][: int(k)] if not cache.has(r["query_id"], c["gallery_id"])]
            if g:
                todo.append((r["query_id"], r["caption_raw"], g))
        n = sum(len(t[2]) for t in todo)
        log(f"{name}: {len(recs)} queries, {n} pairs to score (k={k}, max_side={side}{', upscaled' if up else ''}, {a.scorer})")
        if not todo:
            continue
        if a.scorer == "caption":
            build = CaptionLikelihood(a.model, device="cpu", max_side=side, upscale=up).build
        else:
            # import before the workers fork: on some torch/torchao versions the import itself initializes CUDA
            from transformers import AutoProcessor  # noqa: F401

            build = partial(build_query_batch, make_reranker(a.model, side, "cpu", a.instruct, up))
        dl = DataLoader(QueryBatches(todo, ImageSource(load_dataset(name.split("@")[0], Path(a.data))["images"]), build),
                        batch_size=None, num_workers=a.workers, prefetch_factor=4 if a.workers else None)
        it = iter(dl)
        if rr is None:
            rr = CaptionLikelihood(a.model) if a.scorer == "caption" else make_reranker(a.model, side)
            rr.load()
            run = rr.score if a.scorer == "caption" else partial(score_query_batch, rr)
        t0, done = time.time(), 0
        for qi, (q, gids, batch) in enumerate(it):
            while True:
                try:
                    res = run(batch, max_tokens=a.max_tokens)
                    break
                except torch.cuda.OutOfMemoryError:
                    if a.max_tokens < 1500:
                        raise
                    a.max_tokens //= 2
                    log(f"OOM: max_tokens -> {a.max_tokens}")
                torch.cuda.empty_cache()  # outside the except block, so the failed forward is freed first
            cache.put_many([{"query_id": q, "gallery_id": g, **e, "model_id": Path(a.model).name}
                            for g, e in zip(gids, res)])
            done += len(gids)
            if qi % 25 == 0 or done == n:
                v = done / (time.time() - t0)
                peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
                log(f"{name}: {done}/{n} pairs  {v:.1f}/s  eta {(n - done) / v / 60:.1f} min  vram {peak:.1f} GB")
        log(f"{name}: done in {(time.time() - t0) / 60:.1f} min")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("m2sims", "pool", "check", "score", "top"))
    p.add_argument("--data", default="data")
    p.add_argument("--out-dir", default="runs/m5")
    p.add_argument("--datasets", default="ucc,pab2026")
    p.add_argument("--siglip", default="google/siglip2-so400m-patch14-384")
    p.add_argument("--checkpoint", default="runs/m2/checkpoint_latest.pt")
    p.add_argument("--model", default=None, help="local reranker folder")
    p.add_argument("--instruct", default=None, help="score: replace the M3 instruction (use a separate cache file)")
    p.add_argument("--scorer", choices=("yesno", "caption"), default="yesno", help="caption: log p(caption | image)")
    p.add_argument("--job", action="append", default=[], help="dataset:cache.jsonl:k:max_side[u]")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--n-top", type=int, default=10)
    p.add_argument("--max-side", type=int, default=768)
    p.add_argument("--max-tokens", type=int, default=13000, help="padded LM tokens (KV + suffix) per forward")
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    {"m2sims": m2sims, "pool": pool, "check": check, "score": score, "top": top}[a.stage](a)


if __name__ == "__main__":
    main()
