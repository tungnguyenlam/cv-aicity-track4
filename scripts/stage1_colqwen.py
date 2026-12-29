"""Stage-1 boost: rescore the M2 top-N with a zero-shot multi-vector retriever (Ops-ColQwen3-4B) and fuse it with M2.

    # 1) score every query's top-N candidates (resumable: image embeddings are cached in chunks)
    python scripts/stage1_colqwen.py score --cands cands_ucc_k200.json --images dir:data/PAB2025 \\
        --top-n 200 --emb-cache runs/ops/ucc_emb --out runs/ops/ops_ucc.json
    # 2) labeled sets: Stage-1 metrics of M2, the retriever alone and z / RRF fusions (pick on half A, report half B)
    python scripts/stage1_colqwen.py sweep --cands cands_ucc_k200.json --ops runs/ops/ops_ucc.json
    # 3) write the fused candidate file (records layout: rerank_stage2.py, eval_rerank.py, eval_assign.py read it)
    python scripts/stage1_colqwen.py fuse --cands cands_ucc_k200.json --ops runs/ops/ops_ucc.json \\
        --method z --alpha 0.5 --out cands_ucc_ops.json
    # 4) labeled sets, after reranking every tier's top-K into one cache: M3 / M4 per tier, deltas vs the first tier
    python scripts/stage1_colqwen.py eval --tier m2=cands_ucc_k200.json --tier ops=cands_ucc_ops.json \\
        --cache rerank_ucc_ms384.jsonl

Candidate files may use either layout: ``{"queries": [{"query_id", "caption", "gt_id", "gt_rank", "ids", "s1"}]}``
(``dump_stage1_cands.py``) or ``{"records": [{"query_id", "caption", "caption_raw", "candidates": [...]}]}``
(``predict_pab2026.py``). The retriever reads the raw caption. Only the top N are re-ordered; a GT outside them
keeps rank ``max(M2 gt_rank, N + 1)``, so mAP stays a close lower bound.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.retrieval.stage1_fusion import load_queries, metrics, pipeline, ranks_of  # noqa: E402

DEFAULT_MODEL = "OpenSearch-AI/Ops-Colqwen3-4B"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- candidates


# ----------------------------------------------------------------------------- fusion


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6)


def fused_scores(s1: np.ndarray, ops: np.ndarray, method: str, alpha: float, rrf_k: float) -> np.ndarray:
    """Higher is better. z: alpha * z(M2) + (1 - alpha) * z(ops); rrf: alpha / (k + rank_M2) + (1 - alpha) / (k + rank_ops)."""
    if method == "z":
        return alpha * _z(s1) + (1 - alpha) * _z(ops)
    if method == "rrf":
        r1 = np.empty(len(s1))
        r1[np.argsort(-s1, kind="stable")] = np.arange(1, len(s1) + 1)
        r2 = np.empty(len(ops))
        r2[np.argsort(-ops, kind="stable")] = np.arange(1, len(ops) + 1)
        return alpha / (rrf_k + r1) + (1 - alpha) / (rrf_k + r2)
    raise ValueError(f"method must be z or rrf, got {method!r}")


def order_by(score: np.ndarray, s1: np.ndarray) -> np.ndarray:
    # ties broken by M2 score, then by M2 position
    return np.array(sorted(range(len(score)), key=lambda i: (-score[i], -s1[i], i)))


def head_arrays(q: dict[str, Any], ops: dict[str, list[float]], n: int) -> tuple[np.ndarray, np.ndarray]:
    sc = ops[q["query_id"]]
    if len(sc) < min(n, len(q["ids"])):
        raise ValueError(f"query {q['query_id']}: {len(sc)} retriever scores < top-{n}; rerun score with --top-n {n}")
    m = min(n, len(q["ids"]))
    return np.array(q["s1"][:m]), np.array(sc[:m], dtype=np.float64)


# ----------------------------------------------------------------------------- score


def score(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset

    from scripts.rerank_stage2 import ImageSource

    qs, _ = load_queries(args.cands)
    if args.limit_queries:
        qs = qs[: args.limit_queries]
    docs = list(dict.fromkeys(g for q in qs for g in q["ids"][: args.top_n]))
    log(f"{len(qs)} queries, top-{args.top_n}: {len(docs)} unique images")

    # model code ships with the checkpoint (scripts/ops_colqwen3_embedder.py, transformers trust_remote_code)
    from huggingface_hub import snapshot_download

    import importlib.util

    root = snapshot_download(args.model, allow_patterns=["*.py", "scripts/*.py"])
    # loaded by file path: the repo's own ``scripts`` package would shadow ``scripts.ops_colqwen3_embedder``
    spec = importlib.util.spec_from_file_location("ops_colqwen3_embedder", Path(root) / "scripts/ops_colqwen3_embedder.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    OpsColQwen3Embedder = mod.OpsColQwen3Embedder

    # bf16 on Ampere+ GPUs, fp16 on older GPUs, fp32 on CPU (smoke runs)
    def strip_pad(e):
        # padded positions of a batch come out as zero vectors; a zero doc vector would win MaxSim when every real
        # similarity of a query token is negative, so drop them and store fp16
        return e[e.abs().sum(-1) > 0].to(torch.float16)

    from src.rerank.qwen_reranker import gpu_dtype

    # torch's is_bf16_supported() also says yes to slow emulation (T4)
    dtype = getattr(torch, gpu_dtype()) if torch.cuda.is_available() else torch.float32
    emb = OpsColQwen3Embedder(model_name=args.model, dims=args.dims, dtype=dtype, attn_implementation=args.attn)
    log(f"loaded {args.model} dims={args.dims} dtype={dtype}")

    # queries: raw captions, short batches (padding="longest")
    q_emb = []
    with torch.no_grad():
        for i in range(0, len(qs), args.query_bs):
            q_emb.extend(strip_pad(e) for e in emb.encode_queries([q["caption_raw"] for q in qs[i: i + args.query_bs]]))
    log(f"encoded {len(q_emb)} queries")

    # images: chunk files on disk so a restart only encodes the missing chunks
    cache = Path(args.emb_cache)
    cache.mkdir(parents=True, exist_ok=True)
    meta = {"model": args.model, "dims": args.dims, "chunk": args.chunk}
    mp = cache / "meta.json"
    if mp.exists() and json.loads(mp.read_text()) != meta:
        raise SystemExit(f"{mp} was written with other settings: {mp.read_text()}; use another --emb-cache")
    mp.write_text(json.dumps(meta))
    source = ImageSource(args.images)

    class Chunk(Dataset):
        def __init__(self, names: list[str]) -> None:
            self.names = names

        def __len__(self) -> int:
            return (len(self.names) + args.image_bs - 1) // args.image_bs

        def __getitem__(self, i: int):
            return [source(g) for g in self.names[i * args.image_bs: (i + 1) * args.image_bs]]

    # embedding store keyed by gallery id; per chunk file: {"names": [...], "emb": [tensor (n_tok, dims) fp16]}
    by_name: dict[str, Any] = {}
    n_chunks = (len(docs) + args.chunk - 1) // args.chunk
    t0, done = time.time(), 0
    for c in range(n_chunks):
        names = docs[c * args.chunk: (c + 1) * args.chunk]
        # a chunk is reused only if it holds exactly these names (a different candidate set re-encodes it)
        path = cache / f"chunk_{c:05d}.pt"
        if path.exists():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if payload["names"] == names:
                by_name.update(zip(names, payload["emb"]))
                continue
        out = []
        dl = DataLoader(Chunk(names), batch_size=None, shuffle=False, num_workers=args.workers)
        with torch.no_grad():
            for imgs in dl:
                out.extend(strip_pad(e) for e in emb.encode_images(imgs))
        torch.save({"names": names, "emb": out}, path)
        by_name.update(zip(names, out))
        done += len(names)
        el = time.time() - t0
        left = len(docs) - (c + 1) * args.chunk
        log(f"chunk {c + 1}/{n_chunks}: {done / el:.1f} img/s, eta {max(left, 0) / max(done / el, 1e-6) / 60:.1f} min, "
            f"vram_peak_gb {torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0:.1f}")
    log(f"{len(by_name)} image embeddings ready")

    # MaxSim of each query against its own top-N only
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    scores: dict[str, list[float]] = {}
    for q, qe in zip(qs, q_emb):
        head = q["ids"][: args.top_n]
        s = emb.processor.score_multi_vector([qe.float()], [by_name[g].float() for g in head], device=dev)
        scores[q["query_id"]] = [round(float(x), 5) for x in s.reshape(-1).tolist()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "dims": args.dims, "top_n": args.top_n, "cands": args.cands,
                               "scores": scores}))
    log(f"wrote {out} ({len(scores)} queries)")


# ----------------------------------------------------------------------------- sweep / fuse


def load_ops(path: str) -> dict[str, list[float]]:
    return json.loads(Path(path).read_text())["scores"]


def sweep(args: argparse.Namespace) -> None:
    from src.rerank.fusion import split_halves

    qs, _ = load_queries(args.cands)
    ops = load_ops(args.ops)
    qs = [q for q in qs if q["query_id"] in ops]
    if any(q["gt_id"] is None for q in qs):
        raise SystemExit("sweep needs labels (gt_id / gt_rank)")
    n = args.top_n
    heads = [head_arrays(q, ops, n) for q in qs]
    sel, rep = split_halves(len(qs), seed=args.seed)

    def evaluate(method: str, alpha: float, rrf_k: float) -> np.ndarray:
        orders = [order_by(fused_scores(s1, o, method, alpha, rrf_k), s1) for s1, o in heads]
        return ranks_of(qs, orders, n)

    rows = []
    m2 = ranks_of(qs, [np.arange(len(s1)) for s1, _ in heads], n)
    rows.append({"method": "M2", "alpha": 1.0, "rrf_k": None, "r": m2})
    rows.append({"method": "ops only", "alpha": 0.0, "rrf_k": None, "r": evaluate("z", 0.0, 0)})
    for a in np.round(np.arange(0.1, 1.0, 0.1), 2):
        rows.append({"method": "z", "alpha": float(a), "rrf_k": None, "r": evaluate("z", float(a), 0)})
    for a, k in itertools.product((0.3, 0.4, 0.5, 0.6, 0.7), (10, 30, 60)):
        rows.append({"method": "rrf", "alpha": a, "rrf_k": k, "r": evaluate("rrf", a, k)})
    lines = [f"Stage-1 fusion sweep: {len(qs)} q, top-{n}, half A {len(sel)} / half B {len(rep)} (seed {args.seed})", "",
             "| method | alpha (M2) | rrf k | A mAP | B mAP | B R@1 | B R@5 | B R@10 | B R@20 | B R@50 | all mAP |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        a, b, al = metrics(row["r"][sel]), metrics(row["r"][rep]), metrics(row["r"])
        row.update({"A": a, "B": b, "all": al})
        lines.append(f"| {row['method']} | {row['alpha']} | {row['rrf_k'] or ''} | {a['mAP']} | {b['mAP']} | {b['R@1']} | "
                     f"{b['R@5']} | {b['R@10']} | {b['R@20']} | {b['R@50']} | {al['mAP']} |")
    best = max((r for r in rows if r["method"] in ("z", "rrf")), key=lambda r: r["A"][args.select])
    lines += ["", f"Picked on half A ({args.select}): method {best['method']}, alpha {best['alpha']}, rrf k {best['rrf_k']}"
              f" -> half B {best['B']} (M2 half B {rows[0]['B']})"]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(
            {"best": {k: best[k] for k in ("method", "alpha", "rrf_k", "A", "B", "all")},
             "rows": [{k: r[k] for k in ("method", "alpha", "rrf_k", "A", "B", "all")} for r in rows]}, indent=1))


def fuse(args: argparse.Namespace) -> None:
    qs, meta = load_queries(args.cands)
    ops = load_ops(args.ops)
    missing = [q["query_id"] for q in qs if q["query_id"] not in ops]
    if missing:
        raise SystemExit(f"{len(missing)} queries have no retriever scores, e.g. {missing[:3]}")
    n = args.top_n
    recs = []
    for q in qs:
        s1, o = head_arrays(q, ops, n)
        f = fused_scores(s1, o, args.method, args.alpha, args.rrf_k)
        order = order_by(f, s1)
        cands = [{"gallery_id": q["ids"][j], "s1_score": round(float(f[j]), 6), "s1_m2": q["s1"][j],
                  "s1_ops": float(o[j])} for j in order]
        rec = {"query_id": q["query_id"], "caption": q["caption"], "caption_raw": q["caption_raw"], "candidates": cands}
        if q["gt_id"] is not None:
            rec["gt_gallery_id"] = q["gt_id"]
            rec["gt_rank"] = int(ranks_of([q], [order], n)[0])
        recs.append(rec)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": {**meta, "stage1": "m2+ops", "method": args.method, "alpha": args.alpha,
                                        "rrf_k": args.rrf_k, "top_n": n, "ops": args.ops, "base_cands": args.cands},
                               "records": recs}))
    if all("gt_rank" in r for r in recs):
        log(f"fused Stage 1: {metrics(np.array([r['gt_rank'] for r in recs]))}")
    log(f"wrote {out} ({len(recs)} records, top-{n})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--cands", required=True)
    s.add_argument("--images", required=True, help="dir:<root> | zip:<gallery.zip> (as rerank_stage2.py)")
    s.add_argument("--out", required=True)
    s.add_argument("--emb-cache", required=True, help="Dir for image-embedding chunks (resumable; keep on Drive).")
    s.add_argument("--top-n", type=int, default=200)
    s.add_argument("--model", default=DEFAULT_MODEL)
    s.add_argument("--dims", type=int, default=320)
    s.add_argument("--attn", default="sdpa", choices=("sdpa", "flash_attention_2", "eager"))
    s.add_argument("--image-bs", type=int, default=16)
    s.add_argument("--query-bs", type=int, default=16)
    s.add_argument("--chunk", type=int, default=1024, help="Images per cache file.")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--limit-queries", type=int, default=0, help="First N queries only (smoke).")
    w = sub.add_parser("sweep")
    w.add_argument("--cands", required=True)
    w.add_argument("--ops", required=True)
    w.add_argument("--top-n", type=int, default=200)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--select", default="mAP", help="Half-A metric used to pick the fusion (mAP, R@10, R@50, ...).")
    w.add_argument("--out", default=None, help="Markdown report path (+ .json).")
    f = sub.add_parser("fuse")
    f.add_argument("--cands", required=True)
    f.add_argument("--ops", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--top-n", type=int, default=200)
    f.add_argument("--method", default="z", choices=("z", "rrf"))
    f.add_argument("--alpha", type=float, default=0.5, help="Weight of M2 (z: z-score weight; rrf: RRF weight).")
    f.add_argument("--rrf-k", type=float, default=60.0)
    e = sub.add_parser("eval")
    e.add_argument("--tier", action="append", required=True, help="name=<cands json>; the first tier is the reference.")
    e.add_argument("--cache", required=True, help="Reranker JSONL cache holding every tier's top-K pairs.")
    e.add_argument("--ks", default="20,50")
    e.add_argument("--w-m3", type=float, default=0.85)
    e.add_argument("--ws-m4", default="0.5,0.6,0.7,0.8,0.85", help="M4 head blend weights; picked on half A.")
    e.add_argument("--k-assign", type=int, default=10)
    e.add_argument("--temp", type=float, default=0.3)
    e.add_argument("--slack", type=float, default=3.0)
    e.add_argument("--n-queries", type=int, default=0)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", default=None)
    args = p.parse_args()
    {"score": score, "sweep": sweep, "fuse": fuse, "eval": pipeline}[args.cmd](args)


if __name__ == "__main__":
    main()
