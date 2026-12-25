"""Rank the PAB2026 test gallery for every query and export ``answer.zip`` (top-10 per query).

Uses the same encoder and scoring as ``scripts/eval_stage1.py``: lowercased captions,
``sentence_window_score_mean_max`` (B1) long-query fusion, and for a ``wise_ortho_dora`` checkpoint the
beta-weighted score. It also saves top-``--keep`` candidate IDs and scores for Stage-2 reranking.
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
    component_encode_fn,
    encode_gallery,
    gallery_matrix,
    log,
    make_encode_fn,
    stage1_candidates,
)
from src.eval.submission import export_submission, validate_submission  # noqa: E402
from src.models.siglip2_wrapper import DEFAULT_SIGLIP2_MODEL_ID  # noqa: E402
from src.retrieval.long_query import compute_long_query_sims  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--query-text", default="data/audit/query_text.json")
    p.add_argument("--query-index", default="data/audit/query_index.txt")
    p.add_argument("--gallery-zip", default="data/audit/gallery.zip")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--beta", type=float, default=1.0, help="wise_ortho_dora only.")
    p.add_argument("--long-mode", default="sentence_window_score_mean_max")
    p.add_argument("--no-lower", action="store_true")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--keep", type=int, default=50)
    p.add_argument("--model-id", default=DEFAULT_SIGLIP2_MODEL_ID)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16) \
        if dev.type == "cuda" else torch.float32

    rows = [json.loads(l) for l in Path(args.query_text).read_text().splitlines() if l.strip()]
    qids = [str(r["query_index"]) for r in rows]
    caps = [r["caption"] if args.no_lower else r["caption"].lower() for r in rows]
    members = sorted(n for n in zipfile.ZipFile(args.gallery_zip).namelist() if n.lower().endswith(".jpg"))
    gids = [Path(n).stem for n in members]
    log(f"{len(qids)} queries x {len(gids)} gallery")

    enc = Encoder(args.model_id, args.checkpoint, dev, dtype)
    wise = enc.mode == "wise_ortho_dora"
    feats = encode_gallery(enc, [("zip", args.gallery_zip, m) for m in members], out / "img_pab2026.npz",
                           args.bs, args.workers, 384)
    G = gallery_matrix(feats, wise)
    tc = TextCache(enc)
    sims = compute_long_query_sims(caps, G, enc.tokenizer, make_encode_fn(tc, args.beta if wise else None),
                                   mode=args.long_mode)
    s_app = s_act = None
    if wise:
        s_app = compute_long_query_sims(caps, G, enc.tokenizer, component_encode_fn(tc, "app"), mode=args.long_mode)
        s_act = compute_long_query_sims(caps, G, enc.tokenizer, component_encode_fn(tc, "act"), mode=args.long_mode)
    recs = stage1_candidates(sims, qids, gids, caps, enc.tokenizer, args.keep, sims_app=s_app, sims_act=s_act,
                             raw_caps=[r["caption"] for r in rows])
    (out / "cands_pab2026.json").write_text(json.dumps({
        "meta": {"dataset": "pab2026", "checkpoint": args.checkpoint, "beta": args.beta if wise else None,
                 "long_mode": args.long_mode, "text": "raw" if args.no_lower else "lower", "top_k": args.keep},
        "records": recs}))
    order = np.argsort(-sims, axis=1)[:, : args.keep]
    rankings = {q: [gids[j] for j in order[i]] for i, q in enumerate(qids)}
    (out / f"top{args.keep}.json").write_text(json.dumps(
        {q: {"ids": rankings[q], "scores": [round(float(sims[i, j]), 5) for j in order[i]]} for i, q in enumerate(qids)}))

    valid = set(gids)
    txt, zp = export_submission(rankings, args.query_index, out, topk=10, valid_gallery_ids=valid)
    report = validate_submission(zp, args.query_index, valid_gallery_ids=valid)
    top1 = order[:, 0]
    report["unique_top1"] = int(len(set(top1.tolist())))
    report["config"] = {k: v for k, v in vars(args).items()}
    (out / "predict_report.json").write_text(json.dumps(report, indent=2))
    log(json.dumps(report))


if __name__ == "__main__":
    main()
