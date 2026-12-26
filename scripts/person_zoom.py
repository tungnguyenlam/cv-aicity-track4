"""Zoomed-view reranking: re-score each top-K candidate on an upscaled view (``person``: crop around its detected people;
``full``: the whole image), then blend that logit with the full-image logit before the M3 fusion / CH-SIA.

PAB2026 gallery images are small (sample of 200: median 304 x 214 px) and ``resize_for_qwen3`` never upscales, so
at ``--max-side 768`` about half of the gallery is still seen at ~70 visual tokens.

Motivation (ucc error analysis, 2026-12-26): on rank-1 misses the reranker is nearly indifferent (median logit gap 0.05),
and queries hinge on person details (clothing color / type, action). The reranker only downsizes (``resize_for_qwen3``),
so a person of ~100 px gets a few visual tokens; the crop is upscaled to ``--max-side`` so the same person gets many more.

    # 1) people boxes for every image in the queries' top-K (COCO Faster R-CNN, resumable JSONL)
    python scripts/person_zoom.py detect --cands cands.json --top-k 20 --images dir:data/PAB2025 --out det_ucc.jsonl
    # 2) reranker logits on the zoomed crops (own cache; images without a usable crop are skipped)
    python scripts/person_zoom.py score --cands cands.json --top-k 20 --images dir:data/PAB2025 --det det_ucc.jsonl \\
        --cache rerank_crop_ucc.jsonl --max-side 384
    # 3) labeled sets: logit = lam * full + (1 - lam) * crop, M3 / M4 per lam (lam, w picked on half A)
    python scripts/person_zoom.py eval --cands cands.json --cache rerank_full.jsonl --crop-cache rerank_crop_ucc.jsonl \\
        --group ucc_video
    # 4) blended cache for the unchanged export scripts (eval_rerank.py / eval_assign.py)
    python scripts/person_zoom.py blend --cache rerank_full.jsonl --crop-cache rerank_crop.jsonl --lam 0.5 \\
        --out rerank_blend.jsonl

Crop policy: union box of the people with score >= ``--min-score``, widened by ``--margin`` of its size on every side
(context for interactions), at least ``--min-frac`` of the image side; no crop when the union already covers more than
``--max-area`` of the image (zoom gains nothing) or no person is found.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.retrieval.stage1_fusion import load_queries, load_s2, metrics, to_records  # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def top_images(cands: str, k: int) -> list[str]:
    return list(dict.fromkeys(g for q in load_queries(cands)[0] for g in q["ids"][:k]))


def read_det(path: str) -> dict[str, dict[str, Any]]:
    det = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            det[r["gallery_id"]] = r
    return det


def crop_box(d: dict[str, Any], min_score: float, margin: float, min_frac: float, max_area: float) -> list[int] | None:
    """Zoom box (x0, y0, x1, y1) in pixels, or None when zooming is pointless."""
    W, H = d["size"]
    b = np.array([x[:4] for x in d["boxes"] if x[4] >= min_score], dtype=np.float64)
    if not len(b):
        return None
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    if (x1 - x0) * (y1 - y0) > max_area * W * H:
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w = max((x1 - x0) * (1 + 2 * margin), min_frac * W)
    h = max((y1 - y0) * (1 + 2 * margin), min_frac * H)
    x0, x1 = max(0.0, cx - w / 2), min(float(W), cx + w / 2)
    y0, y1 = max(0.0, cy - h / 2), min(float(H), cy + h / 2)
    return [int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))]


def crops_from(args: argparse.Namespace) -> dict[str, list[int]]:
    out = {}
    for g, d in read_det(args.det).items():
        b = crop_box(d, args.min_score, args.margin, args.min_frac, args.max_area)
        if b is not None:
            out[g] = b
    return out


# ----------------------------------------------------------------------------- detect


def detect(args: argparse.Namespace) -> None:
    import torch
    import torchvision
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms.functional import to_tensor

    from scripts.rerank_stage2 import ImageSource

    have = read_det(args.out)
    todo = [g for g in top_images(args.cands, args.top_k) if g not in have]
    log(f"{len(todo)} images to detect ({len(have)} done)")
    if not todo:
        return
    source = ImageSource(args.images)

    class Images(Dataset):
        def __len__(self) -> int:
            return len(todo)

        def __getitem__(self, i: int):
            im = source(todo[i])
            return todo[i], im.size, to_tensor(im)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.3).to(dev).eval()
    dl = DataLoader(Images(), batch_size=args.bs, num_workers=args.workers, collate_fn=lambda b: list(zip(*b)))
    t0, done = time.time(), 0
    with open(args.out, "a") as f, torch.no_grad():
        for names, sizes, ims in dl:
            outs = model([x.to(dev) for x in ims])
            for g, s, o in zip(names, sizes, outs):
                keep = o["labels"] == 1  # COCO person
                boxes = torch.cat([o["boxes"][keep], o["scores"][keep, None]], 1).cpu().numpy().round(1).tolist()
                f.write(json.dumps({"gallery_id": g, "size": list(s), "boxes": boxes}) + "\n")
            done += len(names)
            if done % (args.bs * 50) < args.bs or done == len(todo):
                log(f"{done}/{len(todo)} images  {done / (time.time() - t0):.1f} img/s")


# ----------------------------------------------------------------------------- score


class CropSource:
    """Picklable gallery-id -> zoomed person crop (upscaled so the long side is ``max_side``)."""

    def __init__(self, source: Any, boxes: dict[str, list[int]], max_side: int, upscale: bool = True) -> None:
        self.source, self.boxes, self.max_side, self.upscale = source, boxes, max_side, upscale

    def __call__(self, gid: str):
        from PIL import Image

        im = self.source(gid)
        # box None = the whole image (view "full": upscaling only)
        if self.boxes[gid] is not None:
            im = im.crop(tuple(self.boxes[gid]))
        # view "base": the image as rerank_stage2.py sees it (the reranker only downsizes)
        if not self.upscale:
            return im
        s = self.max_side / max(im.size)
        return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BICUBIC)


def score(args: argparse.Namespace) -> None:
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader

    from scripts.rerank_stage2 import ImageSource, PairBatches
    from src.rerank.qwen_reranker import QwenVLReranker, RerankScoreCache

    recs = to_records(load_queries(args.cands)[0])
    if args.view == "person":
        if not args.det:
            raise SystemExit("--view person needs --det (output of detect)")
        boxes = crops_from(args)
    else:
        # view "full": every top-K image, whole frame, upscaled to --max-side; "base": no upscaling (plain cache)
        boxes = {c["gallery_id"]: None for r in recs for c in r["candidates"][: args.top_k]}
    cache = RerankScoreCache(args.cache)
    pairs, total = [], 0
    for r in recs:
        for c in r["candidates"][: args.top_k]:
            g = c["gallery_id"]
            if g in boxes:
                total += 1
                if not cache.has(r["query_id"], g):
                    pairs.append((r["query_id"], g, r["caption_raw"]))
    i, n = (int(x) for x in args.shard.split("/"))
    pairs = pairs[i::n]
    n_img = len({g for r in recs for g in [c["gallery_id"] for c in r["candidates"][: args.top_k]]})
    log(f"view {args.view}: {len(boxes)} images with a view; top-{args.top_k}: {total} crop pairs over {n_img} images, {len(pairs)} to score")
    if not pairs:
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = ("bfloat16" if torch.cuda.is_bf16_supported(including_emulation=False) else "float16") if dev.type == "cuda" else "auto"
    rr = QwenVLReranker(model_id=args.model, dtype=dtype, device=dev, max_side=args.max_side)
    rr_cpu = QwenVLReranker(model_id=args.model, device="cpu", max_side=args.max_side)
    rr_cpu.prepare_inputs(["x"], [Image.new("RGB", (64, 64))])  # load the processor before forking
    source = CropSource(ImageSource(args.images), boxes, args.max_side, upscale=args.view != "base")
    dl = DataLoader(PairBatches(pairs, args.bs, source, rr_cpu), batch_size=None, shuffle=False,
                    num_workers=args.workers, prefetch_factor=4 if args.workers else None)
    rr.load()
    t0, done = time.time(), 0
    for bi, (batch, inputs) in enumerate(dl):
        sc = rr.score_inputs(inputs)
        cache.put_many([{"query_id": q, "gallery_id": g, **s, "view": args.view} for (q, g, _), s in zip(batch, sc)])
        done += len(batch)
        if bi % 20 == 0 or done == len(pairs):
            el = time.time() - t0
            log(f"{done}/{len(pairs)} pairs  {done / el:.1f} pairs/s  eta {(len(pairs) - done) / max(done / el, 1e-6) / 60:.1f} min")


# ----------------------------------------------------------------------------- eval / blend


def blended(s2: dict, crop: dict, lam: float, mode: str) -> dict:
    """Full-image cache with logit replaced by the blend where a crop logit exists (prob kept consistent)."""
    out = dict(s2)
    for k, c in crop.items():
        e = s2.get(k)
        if e is None:
            continue
        a, b = float(e["logit"]), float(c["logit"])
        v = lam * a + (1 - lam) * b if mode == "mean" else max(a, lam * a + (1 - lam) * b)
        out[k] = {**e, "logit": v, "prob": float(1 / (1 + np.exp(-v)))}
    return out


def group_rank(rec: dict, ranking: list[str], key) -> int:
    v, seen = key(rec["gt_gallery_id"]), []
    for g in ranking:
        if key(g) == v:
            return len(seen) + 1
        if key(g) not in seen:
            seen.append(key(g))
    return len(seen) + 1 + max(0, int(rec["gt_rank"]) - len(ranking))


def evaluate(args: argparse.Namespace) -> None:
    from src.assignment.m4 import m3_head, m4_rankings
    from src.rerank.fusion import split_halves
    from src.rerank.sweep import apply_config, gt_rank_after

    s2, crop = load_s2(args.cache), load_s2(args.crop_cache)
    recs = to_records(load_queries(args.cands)[0])
    n = len(recs)
    sel, rep = split_halves(n, seed=args.seed)
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(rep), len(rep)) for _ in range(2000)]
    vkey = (lambda g: g.rsplit("_", 1)[0]) if args.group == "ucc_video" else None
    lams = [float(x) for x in args.lams.split(",")]
    ws = [float(x) for x in args.ws.split(",")]
    n_crop = sum(1 for r in recs for c in r["candidates"][: args.crop_k] if (r["query_id"], c["gallery_id"]) in crop)
    lines = [f"Person zoom: {n} q; crop logits for {n_crop} of {n * args.crop_k} top-{args.crop_k} pairs; "
             f"lam = weight of the full-image logit ({args.mode}); w picked on half A from {args.ws}", "",
             "| K | stage | lam | w | A mAP | B mAP | B R@1 | B R@5 | B dmAP vs lam 1 [95% CI] |" + (" B video mAP | B video dmAP [95% CI] |" if vkey else ""),
             "|---|---|---|---|---|---|---|---|---|" + ("---|---|" if vkey else "")]
    rows = []
    for k in [int(x) for x in args.ks.split(",")]:
        need = sum(1 for r in recs for c in r["candidates"][:k] if (r["query_id"], c["gallery_id"]) not in s2)
        if need:
            raise SystemExit(f"{need} top-{k} pairs are not in {args.cache}")
        ref = {}
        for lam in lams:
            sb = blended(s2, crop, lam, args.mode) if lam < 1 else s2
            for stage in ("M3", "M4"):
                best = None
                for w in ws:
                    if stage == "M3":
                        rk, _ = apply_config(recs, sb, [True] * n, k, w)
                    else:
                        heads = [m3_head(r, sb, k, w) for r in recs]
                        rk, _ = m4_rankings(recs, sb, k, w, args.k_assign, "fused", args.temp, args.slack, True, heads=heads)
                    rr = np.array([gt_rank_after(r, x) for r, x in zip(recs, rk)])
                    if best is None or np.mean(1 / rr[sel]) > np.mean(1 / best[1][sel]):
                        best = (w, rr, rk)
                w, rr, rk = best
                vr = np.array([group_rank(r, x, vkey) for r, x in zip(recs, rk)]) if vkey else None
                if (stage, k) not in ref:
                    ref[(stage, k)] = (rr, vr)
                r0, v0 = ref[(stage, k)]
                d = 1 / rr[rep] - 1 / r0[rep]
                ci = np.percentile([d[i].mean() for i in boot], [2.5, 97.5]) * 100
                b = metrics(rr[rep])
                line = (f"| {k} | {stage} | {lam} | {w} | {metrics(rr[sel])['mAP']} | {b['mAP']} | {b['R@1']} | {b['R@5']} | "
                        f"{100 * d.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] |")
                row = {"k": k, "stage": stage, "lam": lam, "w": w, "A": metrics(rr[sel]), "B": b, "dB": round(100 * d.mean(), 2),
                       "ci": [round(float(ci[0]), 2), round(float(ci[1]), 2)]}
                if vkey:
                    dv = 1 / vr[rep] - 1 / v0[rep]
                    civ = np.percentile([dv[i].mean() for i in boot], [2.5, 97.5]) * 100
                    line += f" {metrics(vr[rep])['mAP']} | {100 * dv.mean():+.2f} [{civ[0]:+.2f}, {civ[1]:+.2f}] |"
                    row["B_video"] = metrics(vr[rep])
                lines.append(line)
                rows.append(row)
    picks = []
    for k in [int(x) for x in args.ks.split(",")]:
        for stage in ("M3", "M4"):
            cand = [r for r in rows if r["k"] == k and r["stage"] == stage]
            b = max(cand, key=lambda r: r["A"]["mAP"])
            picks.append(f"{stage} K{k}: lam {b['lam']}, w {b['w']} -> B {b['B']['mAP']} ({b['dB']:+.2f} {b['ci']})")
    lines += ["", "Picked on half A: " + "; ".join(picks)]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps(rows, indent=1))


def blend(args: argparse.Namespace) -> None:
    s2 = blended(load_s2(args.cache), load_s2(args.crop_cache), args.lam, args.mode)
    with open(args.out, "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in s2.values())
    log(f"wrote {args.out} ({len(s2)} pairs, lam {args.lam}, {args.mode})")


def add_crop_policy(p: argparse.ArgumentParser) -> None:
    p.add_argument("--min-score", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.15)
    p.add_argument("--min-frac", type=float, default=0.25, help="Crop side >= this fraction of the image side.")
    p.add_argument("--max-area", type=float, default=0.6, help="No crop if the people box covers more of the image.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--cands", required=True)
    d.add_argument("--top-k", type=int, default=20)
    d.add_argument("--images", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--bs", type=int, default=8)
    d.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("score")
    s.add_argument("--cands", required=True)
    s.add_argument("--top-k", type=int, default=20)
    s.add_argument("--images", required=True)
    s.add_argument("--view", default="person", choices=("person", "full", "base"),
                   help="person: zoomed crop around the detected people; full: the whole image upscaled to --max-side; "
                        "base: the whole image, downsized only (same as rerank_stage2.py, for extra plain pairs).")
    s.add_argument("--det", default=None, help="detect output (view person).")
    s.add_argument("--cache", required=True, help="Crop-logit JSONL cache (separate from the full-image cache).")
    s.add_argument("--model", default="Qwen/Qwen3-VL-Reranker-2B")
    s.add_argument("--max-side", type=int, default=384)
    s.add_argument("--bs", type=int, default=32)
    s.add_argument("--workers", type=int, default=6)
    s.add_argument("--shard", default="0/1", help="i/n: score pairs i, i+n, ... (one cache file per process)")
    add_crop_policy(s)
    e = sub.add_parser("eval")
    e.add_argument("--cands", required=True)
    e.add_argument("--cache", required=True, help="Full-image reranker cache.")
    e.add_argument("--crop-cache", required=True)
    e.add_argument("--crop-k", type=int, default=20, help="Depth the crops were scored at (for the coverage line).")
    e.add_argument("--ks", default="20,50")
    e.add_argument("--lams", default="1.0,0.75,0.5,0.25,0.0")
    e.add_argument("--mode", default="mean", choices=("mean", "max"))
    e.add_argument("--ws", default="0.6,0.7,0.75,0.8,0.85,0.9")
    e.add_argument("--k-assign", type=int, default=10)
    e.add_argument("--temp", type=float, default=0.3)
    e.add_argument("--slack", type=float, default=3.0)
    e.add_argument("--group", default=None, help="ucc_video: also report video-level (sibling-free) mAP.")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", default=None)
    b = sub.add_parser("blend")
    b.add_argument("--cache", required=True)
    b.add_argument("--crop-cache", required=True)
    b.add_argument("--lam", type=float, required=True)
    b.add_argument("--mode", default="mean", choices=("mean", "max"))
    b.add_argument("--out", required=True)
    args = p.parse_args()
    {"detect": detect, "score": score, "eval": evaluate, "blend": blend}[args.cmd](args)


if __name__ == "__main__":
    main()
