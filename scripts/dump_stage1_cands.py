"""Dump the M2 Stage-1 top-K candidates per query for reranking (``ucc``, ``val_syn_18x`` or ``pab2026``).

Stage 1 is unchanged: same encoder and scoring as ``scripts/eval_stage1.py`` / ``predict_pab2026.py``
(lowercased captions, ``sentence_window_score_mean_max``, beta-weighted WiSE score). Output JSON:

    {"dataset", "k", "config", "queries": [{"query_id", "caption" (raw), "gt_id", "gt_rank",
                                            "ids": [K], "s1": [K], "e_app": [K]?, "e_act": [K]?}]}

``gt_rank`` is the GT's 1-based rank over the whole gallery, so metrics stay exact when the GT is outside
the top-K. With ``--parses`` (a ``src/rerank/query_parse.py`` cache), ``e_app`` / ``e_act`` are the M2
appearance / action head similarities between the parsed phrase and each candidate (computed on the K
candidates only, not used for retrieval).
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_stage1 import (  # noqa: E402
    Encoder,
    TextCache,
    encode_gallery,
    gallery_matrix,
    load_ucc,
    load_val_syn,
    log,
    make_encode_fn,
)
from src.models.siglip2_wrapper import DEFAULT_SIGLIP2_MODEL_ID, resolve_torch_dtype  # noqa: E402
from src.rerank.query_parse import ParseCache  # noqa: E402
from src.retrieval.long_query import compute_long_query_sims  # noqa: E402


def load_dataset(args: argparse.Namespace) -> dict:
    """Queries (id, raw caption, gt gallery index or None), gallery ids and image items."""
    if args.dataset == "ucc":
        rows = [json.loads(l) for l in (Path(args.pab_root) / "annotation/test/ucc.json").read_text().splitlines() if l.strip()]
        data = load_ucc(Path(args.pab_root))
        return {"qids": [str(i) for i in range(len(rows))], "captions": data["captions"], "gt": data["gt"],
                "gids": [r["image"] for r in rows], "items": data["items"]}
    if args.dataset == "val_syn_18x":
        m = json.loads(Path(args.manifest).read_text())
        data = load_val_syn(Path(args.manifest), Path(args.val_tar_dir))
        return {"qids": [str(q["query_idx"]) for q in m["queries"]], "captions": data["captions"], "gt": data["gt"],
                "gids": [g["image_id"] for g in m["gallery"]], "items": data["items"]}
    if args.dataset == "pab2026":
        rows = [json.loads(l) for l in Path(args.query_text).read_text().splitlines() if l.strip()]
        members = sorted(n for n in zipfile.ZipFile(args.gallery_zip).namelist() if n.lower().endswith(".jpg"))
        return {"qids": [str(r["query_index"]) for r in rows], "captions": [r["caption"] for r in rows],
                "gt": [None] * len(rows), "gids": [Path(n).stem for n in members],
                "items": [("zip", args.gallery_zip, n) for n in members]}
    raise ValueError(f"unknown dataset {args.dataset!r}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["ucc", "val_syn_18x", "pab2026"])
    p.add_argument("--checkpoint", required=True, help="M2 wise_ortho_dora checkpoint .pt")
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--n-queries", type=int, default=0, help="Keep the first N queries (full gallery); 0 = all.")
    p.add_argument("--parses", default=None, help="Query-parse JSONL; adds e_app / e_act.")
    p.add_argument("--out", required=True)
    p.add_argument("--feat-cache", default=None, help="Gallery feature .npz cache (default: next to --out).")
    p.add_argument("--pab-root", default="data/PAB2025")
    p.add_argument("--manifest", default="data/curated/val_syn_18x_manifest.json")
    p.add_argument("--val-tar-dir", default="data/tars/val")
    p.add_argument("--query-text", default="data/audit/query_text.json")
    p.add_argument("--gallery-zip", default="data/audit/gallery.zip")
    p.add_argument("--model-id", default=DEFAULT_SIGLIP2_MODEL_ID)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save-sims", default=None,
                   help="Also save the full query x gallery M2 score matrix (fp32 .npz with qids / gids; fp16 would create ties), for full-gallery fusion.")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = resolve_torch_dtype("bfloat16") if dev.type == "cuda" else torch.float32
    data = load_dataset(args)
    n = args.n_queries or len(data["qids"])
    qids, caps_raw, gts = data["qids"][:n], data["captions"][:n], data["gt"][:n]
    log(f"{args.dataset}: {n} queries x {len(data['gids'])} gallery")

    enc = Encoder(args.model_id, args.checkpoint, dev, dtype)
    if enc.mode != "wise_ortho_dora":
        raise ValueError(f"expected a wise_ortho_dora (M2) checkpoint, got mode {enc.mode!r}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    feat_cache = Path(args.feat_cache) if args.feat_cache else out.parent / f"img_{args.dataset}_m2.npz"
    feats = encode_gallery(enc, data["items"], feat_cache, args.bs, args.workers, 384)
    G = gallery_matrix(feats, wise=True)

    tc = TextCache(enc)
    sims = compute_long_query_sims([c.lower() for c in caps_raw], G, enc.tokenizer, make_encode_fn(tc, args.beta),
                                   mode="sentence_window_score_mean_max")
    top = np.argsort(-sims, axis=1, kind="stable")[:, : args.k]

    e_app = e_act = None
    if args.parses:
        pc = ParseCache(args.parses)
        missing = [q for q in qids if q not in pc]
        if missing:
            raise KeyError(f"{len(missing)} queries have no parse, e.g. {missing[:3]}")
        app = tc.get([pc.get(q)["appearance"].lower() for q in qids])["z_app"]
        act = tc.get([pc.get(q)["action"].lower() for q in qids])["z_act"]
        g_app = feats["z_app"].astype(np.float32)
        g_act = feats["z_act"].astype(np.float32)
        e_app = np.einsum("qd,qkd->qk", app, g_app[top])
        e_act = np.einsum("qd,qkd->qk", act, g_act[top])

    queries = []
    for i, qid in enumerate(qids):
        row = {"query_id": qid, "caption": caps_raw[i], "gt_id": None, "gt_rank": None,
               "ids": [data["gids"][j] for j in top[i]], "s1": [round(float(sims[i, j]), 6) for j in top[i]]}
        if gts[i] is not None:
            row["gt_id"] = data["gids"][gts[i]]
            row["gt_rank"] = int(np.sum(sims[i] > sims[i, gts[i]])) + 1
        if e_app is not None:
            row["e_app"] = [round(float(x), 6) for x in e_app[i]]
            row["e_act"] = [round(float(x), 6) for x in e_act[i]]
        queries.append(row)

    cfg = {k: v for k, v in vars(args).items()}
    out.write_text(json.dumps({"dataset": args.dataset, "k": args.k, "config": cfg, "queries": queries}))
    if args.save_sims:
        np.savez(args.save_sims, sims=sims.astype(np.float32), qids=np.array(qids), gids=np.array(data["gids"]))
        log(f"wrote {args.save_sims} {sims.shape}")
    ranks = np.array([q["gt_rank"] for q in queries if q["gt_rank"] is not None], dtype=np.float64)
    if len(ranks):
        log(f"stage1 mAP {100 * np.mean(1 / ranks):.2f}  R@1 {100 * np.mean(ranks <= 1):.2f}  "
            f"R@{args.k} {100 * np.mean(ranks <= args.k):.2f}")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
