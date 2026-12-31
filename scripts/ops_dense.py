"""Ops-ColQwen3-4B MaxSim of every query against the whole gallery (resumable image chunks).

    python scripts/ops_dense.py encode --dataset dev --out-dir runs/m7      # -> opsfull_dev.npz (sims fp32, qids, gids)
    python scripts/ops_dense.py pick --dataset dev --out-dir runs/m7        # -> ops_dev.json for pool200_dev.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.stage1_colqwen import DEFAULT_MODEL, log  # noqa: E402


def maxsim(q_emb: list, docs: list, dev: str, block: int = 1024):
    """Rows = queries, columns = docs: sum over query tokens of the best doc-token similarity."""
    import torch

    qlen = torch.tensor([len(q) for q in q_emb], device=dev)
    Q = torch.cat(q_emb).to(dev).float()
    owner = torch.repeat_interleave(torch.arange(len(q_emb), device=dev), qlen)
    cols = []
    for i in range(0, len(docs), block):
        part = docs[i: i + block]
        D = torch.nn.utils.rnn.pad_sequence([d.float() for d in part], batch_first=True).to(dev)
        pad = torch.arange(D.shape[1], device=dev)[None] >= torch.tensor([len(d) for d in part], device=dev)[:, None]
        out = torch.zeros(len(q_emb), len(part), device=dev)
        for s in range(0, len(Q), 512):
            sim = torch.einsum("qd,ntd->qnt", Q[s: s + 512], D).masked_fill(pad[None], -torch.inf).amax(-1)
            out.index_add_(0, owner[s: s + 512], sim)
        cols.append(out.cpu())
    return torch.cat(cols, 1).numpy()


def encode(a: argparse.Namespace) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from torch.utils.data import DataLoader

    from scripts.embed_qwen3vl import load_dataset
    from scripts.rerank_stage2 import ImageSource
    from src.rerank.qwen_reranker import gpu_dtype

    out = Path(a.out_dir) / f"opsfull_{a.dataset}.npz"
    if out.exists():
        return log(f"exists: {out}")
    root = snapshot_download(DEFAULT_MODEL)
    spec = importlib.util.spec_from_file_location("ops_colqwen3_embedder", Path(root) / "scripts/ops_colqwen3_embedder.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dtype = getattr(torch, gpu_dtype())
    emb = mod.OpsColQwen3Embedder(model_name=DEFAULT_MODEL, dims=320, dtype=dtype, attn_implementation="sdpa")
    log(f"loaded {DEFAULT_MODEL} {dtype}")
    ds = load_dataset(a.dataset, Path(a.data))
    gids, caps, src = list(ds["gids"]), ds["caps"], ImageSource(ds["images"])
    if a.limit:
        gids, caps = gids[: a.limit], caps[: a.limit]

    def strip(e):  # padded positions come out as zero vectors
        e = e[e.abs().sum(-1) > 0]
        if not torch.isfinite(e).all():
            raise ValueError("non-finite embedding")
        return e.to(torch.float16)

    def load(g):  # only images above max_side shrink
        im = src(g)
        im.thumbnail((a.max_side, a.max_side))
        return im

    q_emb = [strip(e) for i in range(0, len(caps), 16) for e in emb.encode_queries(list(caps[i: i + 16]))]
    log(f"{len(q_emb)} queries, {sum(map(len, q_emb)) / len(q_emb):.0f} tokens on average")
    cache = Path(a.out_dir) / f"opschunks_{a.dataset}_{a.max_side}{'_lim' if a.limit else ''}"
    cache.mkdir(parents=True, exist_ok=True)
    docs, t0, done = [], time.time(), 0
    for c in range(0, len(gids), a.chunk):
        names, path = gids[c: c + a.chunk], cache / f"{c:06d}.pt"
        p = torch.load(path, weights_only=False) if path.exists() else None
        if p is None or p["names"] != names:
            dl = DataLoader(list(range(0, len(names), 16)), batch_size=None, num_workers=a.workers,
                            collate_fn=lambda i: [load(g) for g in names[i: i + 16]])
            ims = [im for b in dl for im in b]
            # similar sizes share a batch: one large image would otherwise pad the whole batch to its token count
            order, es = sorted(range(len(ims)), key=lambda i: ims[i].width * ims[i].height), [None] * len(ims)
            for i in range(0, len(order), a.bs):
                idx = order[i: i + a.bs]
                for j, e in zip(idx, emb.encode_images([ims[j] for j in idx])):
                    es[j] = strip(e)
            p = {"names": names, "emb": es}
            torch.save(p, path)
            done += len(names)
            r = done / (time.time() - t0)
            log(f"ops {a.dataset}: {c + len(names)}/{len(gids)}  {r:.1f} img/s  eta {(len(gids) - c - len(names)) / r / 60:.0f} min  "
                f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        docs += p["emb"]
    S = maxsim(q_emb, docs, "cuda")
    ref = emb.processor.score_multi_vector([q_emb[0].float()], [d.float() for d in docs[:64]], device="cuda")
    assert np.allclose(S[0, :64], ref.float().cpu().numpy().reshape(-1), atol=1e-2), "MaxSim differs from the model's own"
    np.savez(out, sims=S.astype(np.float32), qids=np.array(ds["qids"][: len(caps)]), gids=np.array(gids))
    if "gt" in ds and not a.limit:
        pos = {g: j for j, g in enumerate(gids)}
        g = S[np.arange(len(S)), [pos[x] for x in ds["gt"]]]
        r = 1 + (S > g[:, None]).sum(1)
        log(f"ops alone mAP {100 * np.mean(1 / r):.2f} R@1 {100 * np.mean(r <= 1):.2f} R@50 {100 * np.mean(r <= 50):.2f}")
    log(f"wrote {out}")


def pick(a: argparse.Namespace) -> None:
    out = Path(a.out_dir)
    z = np.load(out / f"opsfull_{a.dataset}.npz")
    row, col = {str(q): i for i, q in enumerate(z["qids"])}, {str(g): j for j, g in enumerate(z["gids"])}
    S, recs = z["sims"], json.loads((out / f"pool200_{a.dataset}.json").read_text())["records"]
    sc = {str(r["query_id"]): [round(float(S[row[str(r["query_id"])], col[str(c["gallery_id"])]]), 5) for c in r["candidates"]]
          for r in recs}
    (out / f"ops_{a.dataset}.json").write_text(json.dumps({"model": DEFAULT_MODEL, "scores": sc}))
    log(f"wrote ops_{a.dataset}.json ({len(sc)} queries)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("encode", "pick"))
    p.add_argument("--dataset", default="dev")
    p.add_argument("--data", default="data")
    p.add_argument("--out-dir", default="runs/m7")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-side", type=int, default=768, help="Long side cap in px (as the reranker input).")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    {"encode": encode, "pick": pick}[a.cmd](a)
