"""Encode queries and gallery with Qwen3-VL-Embedding (second Stage-1 retriever for M5).

Prompt layout and last-token pooling follow the model's own ``scripts/qwen3_vl_embedding.py``: system = instruction,
user = image or text, generation prompt appended, L2-normalised hidden state of the last real token.

    python scripts/embed_qwen3vl.py --model <local dir of Qwen3-VL-Embedding-8B> --datasets ucc,pab2026 --out-dir runs/m5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.rerank_stage2 import ImageSource, log  # noqa: E402
from src.rerank.qwen_reranker import gpu_dtype, int8_kwargs, resize_for_qwen3  # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
DOC_INSTRUCT = "Represent the user's input."
QUERY_INSTRUCT = "Retrieve the surveillance image that matches the described person, clothing, action and scene."


def load_dataset(name: str, data: Path) -> dict:
    """Return ``qids, caps, gids, images`` (an ``ImageSource`` spec) in a fixed order."""
    if name == "pab2026":
        rows = [json.loads(l) for l in (data / "audit/query_text.json").read_text().splitlines() if l.strip()]
        spec = f"zip:{data / 'audit/gallery.zip'}"
        names = sorted(n for n in zipfile.ZipFile(data / "audit/gallery.zip").namelist() if n.lower().endswith(".jpg"))
        return {"qids": [str(r["query_index"]) for r in rows], "caps": [r["caption"] for r in rows],
                "gids": [Path(n).stem for n in names], "images": spec}
    if name == "ucc":
        rows = [json.loads(l) for l in (data / "PAB2025/annotation/test/ucc.json").read_text().splitlines() if l.strip()]
        caps = [r["caption"][0] if isinstance(r["caption"], list) else r["caption"] for r in rows]
        return {"qids": [str(i) for i in range(len(rows))], "caps": caps, "gids": [str(r["image"]) for r in rows],
                "images": f"dir:{data / 'PAB2025'}"}
    if name == "dev":  # scripts/build_real_dev.py: ucc + COCO queries in one large real gallery
        d = json.loads((data / "dev/dev.json").read_text())
        return {"qids": [q["qid"] for q in d["queries"]], "caps": [q["caption"] for q in d["queries"]], "gids": d["gallery"],
                "images": f"dir:{data / 'dev/images'}", "gt": [q["gt"] for q in d["queries"]]}
    if name == "twin":  # scripts/build_twin_dev.py: every query has one rival image from the same video
        d = json.loads((data / "twin/twin.json").read_text())
        return {"qids": [q["qid"] for q in d["queries"]], "caps": [q["caption"] for q in d["queries"]], "gids": d["gallery"],
                "images": f"dir:{data / 'twin/images'}", "gt": [q["gt"] for q in d["queries"]]}
    raise ValueError(f"unknown dataset {name!r}")


def messages(instruct: str, *, text: str | None = None, image=None) -> list[dict]:
    content = {"type": "image", "image": image} if image is not None else {"type": "text", "text": text}
    return [{"role": "system", "content": [{"type": "text", "text": instruct}]}, {"role": "user", "content": [content]}]


class ImageBatches(Dataset):
    def __init__(self, batches: list[list[str]], source: ImageSource, proc, max_side: int) -> None:
        self.batches = batches
        self.source, self.proc, self.max_side = source, proc, max_side

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, i: int):
        ims = [resize_for_qwen3(self.source(g), self.max_side) for g in self.batches[i]]
        text = self.proc.apply_chat_template(messages(DOC_INSTRUCT, image=ims[0]), tokenize=False,
                                             add_generation_prompt=True)
        return self.proc(text=[text] * len(ims), images=ims, padding=True, return_tensors="pt")


def size_batches(gids: list[str], pixels: list[int], bs: int, budget: int = 6_500_000) -> list[list[str]]:
    """Batches of similar image size (a large image pads its whole batch): at most ``bs`` images and ``budget`` pixels.

    The largest batch comes first, so running out of memory shows up at once; the rest is shuffled for an honest ETA.
    """
    out, cur, tot = [], [], 0
    for px, g in sorted(zip(pixels, gids), reverse=True):
        if cur and (len(cur) == bs or tot + px > budget):
            out.append(cur)
            cur, tot = [], 0
        cur.append(g)
        tot += px
    out += [cur] if cur else []
    rest = out[1:]
    np.random.default_rng(0).shuffle(rest)
    return out[:1] + rest


def capped_pixels(source: ImageSource, gids: list[str], max_side: int, workers: int) -> list[int]:
    dl = DataLoader(list(range(0, len(gids), 64)), batch_size=None, num_workers=workers,
                    collate_fn=lambda i: [source(g).size for g in gids[i : i + 64]])
    return [int(w * h * min(1.0, max_side / max(w, h)) ** 2) for b in dl for w, h in b]


def save(out: Path, q, g, qids, done_gids, gids) -> None:
    """Rows go back to the dataset order: the M2 similarity matrix has no ids of its own."""
    pos = {x: i for i, x in enumerate(done_gids)}
    if set(pos) != set(gids):
        raise ValueError(f"{len(pos)} embedded images, {len(gids)} expected")
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, q=q, g=g[[pos[x] for x in gids]], qids=np.array(qids), gids=np.array(gids))
    tmp.rename(out)
    log(f"wrote {out}")


def merge(out: Path, ds: dict, n: int) -> None:
    ps = [np.load(out.with_name(f"{out.stem}.{i}of{n}.npz")) for i in range(n)]
    save(out, ps[0]["q"], np.concatenate([p["g"] for p in ps]), ds["qids"], [str(x) for p in ps for x in p["gids"]], ds["gids"])


@torch.inference_mode()
def pool(model, inputs) -> np.ndarray:
    # left padding: the last position of every row is its last real token
    h = model(**inputs.to(model.device), use_cache=False).last_hidden_state[:, -1]
    return F.normalize(h.float(), dim=-1).cpu().numpy().astype(np.float16)


def encode(model, proc, ds: dict, it, out: Path, done_gids: list[str]) -> None:
    q_parts = []
    for i in range(0, len(ds["caps"]), 64):
        texts = [proc.apply_chat_template(messages(QUERY_INSTRUCT, text=c), tokenize=False, add_generation_prompt=True)
                 for c in ds["caps"][i : i + 64]]
        q_parts.append(pool(model, proc(text=texts, padding=True, return_tensors="pt")))
    t0, done, g_parts = time.time(), 0, []
    part = out.with_suffix(".partial.npz")
    for bi, inputs in enumerate(it):
        g_parts.append(pool(model, inputs))
        done += len(g_parts[-1])
        if bi % 100 == 99:  # copy this file off the VM: a lost VM then costs minutes, not the run
            np.savez(part.with_suffix(".tmp.npz"), g=np.concatenate(g_parts), gids=np.array(done_gids[:done]))
            part.with_suffix(".tmp.npz").rename(part)
        if bi % 40 == 0 or done == len(ds["gids"]):
            r = done / (time.time() - t0)
            log(f"{out.stem}: {done}/{len(ds['gids'])} images  {r:.1f}/s  eta {(len(ds['gids']) - done) / r / 60:.1f} min")
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, np.concatenate(q_parts), np.concatenate(g_parts), ds["qids"], done_gids, ds["gids"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="local model folder")
    p.add_argument("--datasets", default="ucc,pab2026")
    p.add_argument("--data", default="data")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-side", type=int, default=768)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="smoke: first N queries and gallery images")
    p.add_argument("--shard", default="0/1", help="i/n: embed every n-th image into emb_<name>.<i>of<n>.npz")
    p.add_argument("--merge", type=int, default=0, help="join n shards (CPU) and exit")
    args = p.parse_args()
    if args.merge:
        for name in args.datasets.split(","):
            merge(Path(args.out_dir) / f"emb_{name}.npz", load_dataset(name, Path(args.data)), args.merge)
        return
    si, sn = map(int, args.shard.split("/"))
    from transformers import AutoProcessor, Qwen3VLModel

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoProcessor.from_pretrained(args.model, padding_side="left")
    model = None
    for name in args.datasets.split(","):
        out = Path(args.out_dir) / (f"emb_{name}.npz" if sn == 1 else f"emb_{name}.{si}of{sn}.npz")
        if out.is_file():
            log(f"exists: {out}")
            continue
        ds = load_dataset(name, Path(args.data))
        if args.limit:
            for k in ("qids", "caps", "gids"):
                ds[k] = ds[k][: args.limit]
        src, ds["gids"] = ImageSource(ds["images"]), list(ds["gids"])[si::sn]
        batches = size_batches(ds["gids"], capped_pixels(src, ds["gids"], args.max_side, args.workers), args.bs)
        dl = DataLoader(ImageBatches(batches, src, proc, args.max_side),
                        batch_size=None, num_workers=args.workers, prefetch_factor=4 if args.workers else None)
        it = iter(dl)  # workers decode while the weights load
        if model is None:
            # The checkpoint is saved from the CausalLM class ("model." prefix). Without the mapping every weight is
            # reported missing and silently re-initialised at random, so any missing key is fatal here.
            model, info = Qwen3VLModel.from_pretrained(args.model, dtype=getattr(torch, gpu_dtype()), output_loading_info=True,
                                                       key_mapping={r"^model\.": ""},
                                                       **(int8_kwargs(dev) or {"device_map": str(dev)}))
            if info["missing_keys"] or info["mismatched_keys"]:
                raise RuntimeError(f"weights not loaded: {list(info['missing_keys'])[:3]} ...")
            model.eval()
        log(f"{name}: {len(ds['qids'])} queries x {len(ds['gids'])} images on {dev}")
        encode(model, proc, ds, it, out, [g for b in batches for g in b])


if __name__ == "__main__":
    main()
