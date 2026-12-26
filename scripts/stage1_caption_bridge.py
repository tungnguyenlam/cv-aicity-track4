"""Stage-1 caption bridge: caption every gallery image with a zero-shot VLM, match query text to gallery captions with a
text embedder, and fuse that text-text score with the M2 image-text score over the whole gallery.

The PAB2026 queries are VLM-style descriptions ("The image shows ...", median 47 words). A caption of the gallery image
written by another VLM lives in the same text space, so the text channel does not depend on the synthetic-to-real image
gap that limits M2. Only the gallery is captioned; the query captions are used as given.

    # 0) M2 scores over the full gallery (dump_stage1_cands.py --save-sims sims.npz), then:
    # 1) caption the gallery (resumable JSONL; --shard i/n runs several processes on one GPU)
    python scripts/stage1_caption_bridge.py caption --sims sims.npz --images dir:data/PAB2025 --out caps_ucc.jsonl
    # 2) embed query captions and gallery captions
    python scripts/stage1_caption_bridge.py embed --sims sims.npz --cands cands.json --captions caps_ucc.jsonl --out emb.npz
    # 3) labeled sets: Stage-1 metrics of M2, text only and alpha * z(M2) + (1 - alpha) * z(text); alpha picked on half A
    python scripts/stage1_caption_bridge.py sweep --sims sims.npz --emb emb.npz --cands cands.json --group ucc_video
    # 4) fused top-N candidate file (records layout, for rerank_stage2.py / eval_rerank.py / eval_assign.py)
    python scripts/stage1_caption_bridge.py fuse --sims sims.npz --emb emb.npz --cands cands.json --alpha 0.6 --out fused.json
    # 5) labeled sets, after reranking each candidate set's top-K into one cache: M3 / M4, deltas vs the first tier
    python scripts/stage1_caption_bridge.py eval --tier M2=cands.json --tier M2+cap=fused.json --cache rerank.jsonl

z-scores are taken per query over the whole gallery, so the fused list can hold images that M2 ranks anywhere, and the
GT rank stays exact (full gallery).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.retrieval.stage1_fusion import load_queries, metrics, pipeline  # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DEFAULT_CAPTIONER = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_EMBEDDER = "Qwen/Qwen3-Embedding-0.6B"
CAPTION_PROMPT = (
    "Describe this image in 3 to 5 sentences for a person-search system. First describe every visible person: gender, "
    "approximate age, clothing colors and types, accessories, and exactly what they are doing, including any interaction "
    "with other people, vehicles or objects. Then briefly describe the setting. Describe only what is visible."
)
QUERY_INSTRUCT = "Given a description of a surveillance image, retrieve the description of the same image"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_sims(path: str) -> tuple[np.ndarray, list[str], list[str]]:
    z = np.load(path)
    return z["sims"].astype(np.float32), [str(x) for x in z["qids"]], [str(x) for x in z["gids"]]


def read_captions(spec: str) -> dict[str, str]:
    """Union of caption JSONL files (glob allowed, e.g. caps_*.jsonl); cut lines are skipped."""
    caps = {}
    for path in sorted(glob.glob(spec)):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            caps[r["gallery_id"]] = r["caption"]
    return caps


# ----------------------------------------------------------------------------- caption


def caption(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset

    from scripts.rerank_stage2 import ImageSource
    from src.rerank.query_parse import chat_inputs, load_qwen3_vl

    _, _, gids = load_sims(args.sims)
    i, n = (int(x) for x in args.shard.split("/"))
    todo = gids[i::n]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    have = read_captions(str(out)) if out.exists() else {}
    todo = [g for g in todo if g not in have]
    log(f"shard {i}/{n}: {len(todo)} images to caption ({len(have)} already in {out})")
    if args.limit:
        todo = todo[: args.limit]
    if not todo:
        return
    source = ImageSource(args.images)

    class Batches(Dataset):
        def __len__(self) -> int:
            return (len(todo) + args.bs - 1) // args.bs

        def __getitem__(self, b: int):
            names = todo[b * args.bs: (b + 1) * args.bs]
            ims = []
            for g in names:
                im = source(g)
                # cap the long side: bounds the visual tokens per image (Qwen3-VL: one token per 32x32 px)
                s = args.max_side / max(im.size)
                if s < 1:
                    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))))
                ims.append(im)
            return names, ims

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dev == "cuda" else torch.float32
    model, proc = load_qwen3_vl(args.model, device=dev, dtype=dtype)
    log(f"loaded {args.model} on {dev} ({dtype})")
    dl = DataLoader(Batches(), batch_size=None, shuffle=False, num_workers=args.workers)
    t0, done = time.time(), 0
    with open(out, "a") as f, torch.no_grad():
        for names, ims in dl:
            conv = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": args.prompt}]}]
                    for im in ims]
            inputs = chat_inputs(proc, conv).to(model.device)
            gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            texts = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            f.writelines(json.dumps({"gallery_id": g, "caption": t.strip(), "model": args.model}) + "\n"
                         for g, t in zip(names, texts))
            f.flush()
            done += len(names)
            if done % (args.bs * 10) < args.bs or done == len(todo):
                el = time.time() - t0
                peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0.0
                log(f"{done}/{len(todo)} images  {done / el:.2f} img/s  eta {(len(todo) - done) / (done / el) / 60:.0f} min  "
                    f"vram_peak_gb {peak:.1f}")
    log(f"done: {done} captions -> {out}")


# ----------------------------------------------------------------------------- embed


def embed(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    _, qids, gids = load_sims(args.sims)
    qs = {q["query_id"]: q["caption_raw"] for q in load_queries(args.cands)[0]}
    caps = read_captions(args.captions)
    miss_q = [q for q in qids if q not in qs]
    miss_g = [g for g in gids if g not in caps]
    if miss_q or miss_g:
        raise SystemExit(f"missing {len(miss_q)} query texts and {len(miss_g)} gallery captions (e.g. {miss_g[:3]})")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModel.from_pretrained(args.model, dtype=dtype).to(dev).eval()

    @torch.no_grad()
    def enc(texts: list[str]) -> np.ndarray:
        out = []
        # long texts first, so a batch holds texts of similar length
        order = np.argsort([-len(t) for t in texts], kind="stable")
        for b in range(0, len(texts), args.bs):
            batch = [texts[j] for j in order[b: b + args.bs]]
            x = tok(batch, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(dev)
            h = model(**x).last_hidden_state
            # last-token pooling (left padding puts the last real token at -1), as in the Qwen3-Embedding card
            out.append(F.normalize(h[:, -1].float(), dim=-1).cpu().numpy())
        e = np.concatenate(out)
        res = np.empty_like(e)
        res[order] = e
        return res

    instr = f"Instruct: {args.instruct}\nQuery:" if args.instruct else ""
    Q = enc([instr + qs[q] for q in qids])
    G = enc([caps[g] for g in gids])
    np.savez(args.out, q=Q.astype(np.float16), g=G.astype(np.float16), qids=np.array(qids), gids=np.array(gids),
             model=args.model, instruct=args.instruct)
    log(f"wrote {args.out}: q {Q.shape}, g {G.shape} ({args.model})")


# ----------------------------------------------------------------------------- sweep / fuse


def _zrows(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def channels(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Row-z-scored M2 and text score matrices over the full gallery (same query / gallery order)."""
    S, qids, gids = load_sims(args.sims)
    e = np.load(args.emb)
    if [str(x) for x in e["qids"]] != qids or [str(x) for x in e["gids"]] != gids:
        raise SystemExit("--emb was built from another --sims (query / gallery order differs)")
    T = e["q"].astype(np.float32) @ e["g"].astype(np.float32).T
    return _zrows(S), _zrows(T), qids, gids


def gt_ranks(F_: np.ndarray, gt_idx: np.ndarray) -> np.ndarray:
    g = F_[np.arange(len(F_)), gt_idx][:, None]
    return (F_ > g).sum(1) + 1


def group_ranks(F_: np.ndarray, gt_idx: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Rank of the GT's group when every group is collapsed to its best-scored member (video-level retrieval)."""
    n_g = groups.max() + 1
    out = np.zeros(len(F_), dtype=np.int64)
    for i in range(len(F_)):
        best = np.full(n_g, -np.inf)
        np.maximum.at(best, groups, F_[i])
        out[i] = int((best > best[groups[gt_idx[i]]]).sum()) + 1
    return out


def group_ids(gids: list[str], kind: str | None) -> np.ndarray | None:
    if not kind:
        return None
    if kind != "ucc_video":
        raise SystemExit(f"unknown --group {kind!r}")
    # ucc/<Class>/<video>_<frame>.jpg -> one group per video
    keys = [g.rsplit("_", 1)[0] for g in gids]
    idx = {k: j for j, k in enumerate(dict.fromkeys(keys))}
    return np.array([idx[k] for k in keys])


def sweep(args: argparse.Namespace) -> None:
    from src.rerank.fusion import split_halves

    ZS, ZT, qids, gids = channels(args)
    gq = {q["query_id"]: q["gt_id"] for q in load_queries(args.cands)[0]}
    gpos = {g: j for j, g in enumerate(gids)}
    gt = np.array([gpos[gq[q]] for q in qids])
    sel, rep = split_halves(len(qids), seed=args.seed)
    groups = group_ids(gids, args.group)
    rows = []
    for a in [round(x, 2) for x in np.arange(0.0, 1.0001, 0.1)]:
        F_ = a * ZS + (1 - a) * ZT
        r = gt_ranks(F_, gt)
        row = {"alpha": a, "A": metrics(r[sel]), "B": metrics(r[rep]), "all": metrics(r)}
        if groups is not None:
            row["B_group"] = metrics(group_ranks(F_[rep], gt[rep], groups))
        rows.append(row)
    lines = [f"Caption bridge sweep: {len(qids)} q x {len(gids)} gallery; alpha = weight of z(M2) (1.0 = M2 only, 0.0 = text only); "
             f"half A {len(sel)} / B {len(rep)} (seed {args.seed}); emb {args.emb}", "",
             "| alpha | A mAP | B mAP | B R@1 | B R@5 | B R@10 | B R@50 | all mAP |" + (" B video mAP | B video R@1 |" if groups is not None else ""),
             "|---|---|---|---|---|---|---|---|" + ("---|---|" if groups is not None else "")]
    for row in rows:
        a, b, al = row["A"], row["B"], row["all"]
        lines.append(f"| {row['alpha']} | {a['mAP']} | {b['mAP']} | {b['R@1']} | {b['R@5']} | {b['R@10']} | {b['R@50']} | {al['mAP']} |"
                     + (f" {row['B_group']['mAP']} | {row['B_group']['R@1']} |" if groups is not None else ""))
    best = max(rows[:-1], key=lambda r: r["A"][args.select])   # alpha < 1, i.e. the text channel is used
    lines += ["", f"Picked on half A ({args.select}): alpha {best['alpha']} -> half B {best['B']} (M2 only: {rows[-1]['B']})"]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps({"best": best, "rows": rows}, indent=1))


def fuse(args: argparse.Namespace) -> None:
    ZS, ZT, qids, gids = channels(args)
    qs = {q["query_id"]: q for q in load_queries(args.cands)[0]}
    F_ = args.alpha * ZS + (1 - args.alpha) * ZT
    top = np.argsort(-F_, axis=1, kind="stable")[:, : args.top_n]
    gpos = {g: j for j, g in enumerate(gids)}
    recs = []
    for i, qid in enumerate(qids):
        q = qs[qid]
        cands = [{"gallery_id": gids[j], "s1_score": round(float(F_[i, j]), 5), "s1_m2": round(float(ZS[i, j]), 4),
                  "s1_txt": round(float(ZT[i, j]), 4)} for j in top[i]]
        rec = {"query_id": qid, "caption": q["caption"], "caption_raw": q["caption_raw"], "candidates": cands}
        if q["gt_id"] is not None:
            rec["gt_gallery_id"] = q["gt_id"]
            rec["gt_rank"] = int((F_[i] > F_[i, gpos[q["gt_id"]]]).sum()) + 1
        recs.append(rec)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": {"stage1": "m2+caption_bridge", "alpha": args.alpha, "top_n": args.top_n,
                                        "sims": args.sims, "emb": args.emb, "base_cands": args.cands},
                               "records": recs}))
    if all("gt_rank" in r for r in recs):
        log(f"fused Stage 1: {metrics(np.array([r['gt_rank'] for r in recs]))}")
    log(f"wrote {out} ({len(recs)} records, top-{args.top_n})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("caption")
    c.add_argument("--sims", required=True, help="dump_stage1_cands.py --save-sims output (gives the gallery ids).")
    c.add_argument("--images", required=True, help="dir:<root> | zip:<gallery.zip> (as rerank_stage2.py)")
    c.add_argument("--out", required=True, help="Caption JSONL (appended; resumable).")
    c.add_argument("--model", default=DEFAULT_CAPTIONER)
    c.add_argument("--prompt", default=CAPTION_PROMPT)
    c.add_argument("--max-side", type=int, default=640)
    c.add_argument("--max-new-tokens", type=int, default=200)
    c.add_argument("--bs", type=int, default=16)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--shard", default="0/1", help="i/n: caption gallery images i, i+n, i+2n, ...")
    c.add_argument("--limit", type=int, default=0, help="Caption at most N images (smoke).")
    e = sub.add_parser("embed")
    e.add_argument("--sims", required=True)
    e.add_argument("--cands", required=True, help="Candidate file of the same queries (for the raw query captions).")
    e.add_argument("--captions", required=True, help="Caption JSONL path or glob (caps_*.jsonl).")
    e.add_argument("--out", required=True)
    e.add_argument("--model", default=DEFAULT_EMBEDDER)
    e.add_argument("--instruct", default=QUERY_INSTRUCT, help="Query-side instruction ('' for none).")
    e.add_argument("--bs", type=int, default=64)
    e.add_argument("--max-len", type=int, default=512)
    for name in ("sweep", "fuse"):
        s = sub.add_parser(name)
        s.add_argument("--sims", required=True)
        s.add_argument("--emb", required=True)
        s.add_argument("--cands", required=True, help="Candidate file of the same queries (captions, gt).")
        if name == "sweep":
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--select", default="mAP")
            s.add_argument("--group", default=None, help="ucc_video: also report video-level (sibling-free) metrics.")
            s.add_argument("--out", default=None)
        else:
            s.add_argument("--alpha", type=float, required=True, help="Weight of z(M2); 1 - alpha goes to the text channel.")
            s.add_argument("--top-n", type=int, default=200)
            s.add_argument("--out", required=True)
    v = sub.add_parser("eval", help="M3 / M4 per candidate set after reranking (see src/retrieval/stage1_fusion.py).")
    v.add_argument("--tier", action="append", required=True, help="name=<cands json>; the first tier is the reference.")
    v.add_argument("--cache", required=True)
    v.add_argument("--ks", default="20,50")
    v.add_argument("--w-m3", type=float, default=0.85)
    v.add_argument("--ws-m4", default="0.5,0.6,0.7,0.8,0.85")
    v.add_argument("--k-assign", type=int, default=10)
    v.add_argument("--temp", type=float, default=0.3)
    v.add_argument("--slack", type=float, default=3.0)
    v.add_argument("--n-queries", type=int, default=0)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--out", default=None)
    args = p.parse_args()
    {"caption": caption, "embed": embed, "sweep": sweep, "fuse": fuse, "eval": pipeline}[args.cmd](args)


if __name__ == "__main__":
    main()
