"""Show Qwen3-VL-Instruct the two best images of a query together and ask which one matches the description.

    select  CPU: pool_<ds>@pair.json = best two images of every query before matching (settings from m5_config.json)
    score   GPU: asks twice per query with the images swapped; appends to <cache>.jsonl (resumable)

``u`` = mean over both orders of log P(image ranked 1) - log P(image ranked 2): a bias for the first-shown image cancels.
scripts/twin_eval.py adds ``u`` to the scores before matching.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.embed_qwen3vl import load_dataset  # noqa: E402
from scripts.rerank_stage2 import ImageSource, log  # noqa: E402
from src.rerank.qwen_reranker import gpu_dtype, int8_kwargs, resize_for_qwen3  # noqa: E402

ASK = ("Description: {c}\n\nThe two images may show the same people and place at different moments. Compare what the people are "
       "doing, their posture and position, and the objects around them. Which image matches the description better? "
       "Answer with only the letter A or B.")


def messages(caption: str, a, b) -> list[dict]:
    return [{"role": "user", "content": [{"type": "text", "text": "Image A:"}, {"type": "image", "image": a},
                                         {"type": "text", "text": "Image B:"}, {"type": "image", "image": b},
                                         {"type": "text", "text": ASK.format(c=caption)}]}]


def select(a: argparse.Namespace) -> None:
    from scripts.twin_eval import Scores

    d = Scores(Path(a.out_dir), a.dataset, a.zoom)
    top = np.argsort(-d.fused(), axis=1, kind="stable")[:, :2]
    recs = [{"query_id": r["query_id"], "caption_raw": r["caption_raw"], "pair": [d.ids[i][j] for j in top[i]]}
            for i, r in enumerate(d.recs)]
    Path(a.out_dir, f"pool_{a.dataset}@pair.json").write_text(json.dumps({"records": recs}))
    print(f"{a.dataset}: {len(recs)} pairs")


class Asks(Dataset):
    """One item = one query, both image orders, preprocessed in a worker."""

    def __init__(self, todo: list[dict], src: ImageSource, proc, side: int) -> None:
        self.todo, self.src, self.proc, self.side = todo, src, proc, side

    def __len__(self) -> int:
        return len(self.todo)

    def __getitem__(self, i: int):
        r = self.todo[i]
        x, y = (resize_for_qwen3(self.src(g), self.side, True) for g in r["pair"])
        text = [self.proc.apply_chat_template(messages(r["caption_raw"], *p), tokenize=False, add_generation_prompt=True)
                for p in ((x, y), (y, x))]
        return r, self.proc(text=text, images=[x, y, y, x], padding=True, return_tensors="pt")


@torch.inference_mode()
def score(a: argparse.Namespace) -> None:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    recs = json.loads(Path(a.out_dir, f"pool_{a.dataset}@pair.json").read_text())["records"]
    cache = Path(a.cache)
    have = {(o["query_id"], *o["pair"]) for o in map(json.loads, cache.read_text().splitlines())} if cache.is_file() else set()
    todo = [r for r in recs[: a.limit or None] if (r["query_id"], *r["pair"]) not in have]
    log(f"{a.dataset}: {len(todo)} of {len(recs)} queries to ask")
    if not todo:
        return
    proc = AutoProcessor.from_pretrained(a.model, padding_side="left")
    letter = [[t for t in {proc.tokenizer.encode(p + x, add_special_tokens=False)[0] for p in ("", " ")}] for x in "AB"]
    dl = DataLoader(Asks(todo, ImageSource(load_dataset(a.dataset, Path(a.data))["images"]), proc, a.max_side), batch_size=None,
                    num_workers=a.workers, prefetch_factor=4 if a.workers else None)
    it = iter(dl)
    model, info = Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=getattr(torch, gpu_dtype()), output_loading_info=True,
                                                                  **(int8_kwargs("cuda") or {"device_map": "cuda"}))
    if info["missing_keys"]:
        raise RuntimeError(f"weights not loaded: {list(info['missing_keys'])[:3]}")
    model.eval()
    t0 = time.time()
    with cache.open("a") as f:
        for n, (r, x) in enumerate(it, 1):
            lp = model(**x.to(model.device), logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
            la, lb = (lp[:, t].logsumexp(-1).tolist() for t in letter)
            if n == 1:
                log(f"first answers {[proc.tokenizer.decode([int(t)]) for t in lp.argmax(-1)]}, P(A or B) {np.exp(np.logaddexp(la, lb)).round(3)}")
            d1, d2 = la[0] - lb[0], lb[1] - la[1]  # both: how much the rank-1 image is preferred
            f.write(json.dumps({"query_id": r["query_id"], "pair": r["pair"], "u": (d1 + d2) / 2, "d": [d1, d2]}) + "\n")
            if n % 25 == 0 or n == len(todo):
                f.flush()
                v = n / (time.time() - t0)
                log(f"{a.dataset}: {n}/{len(todo)} queries  {v:.2f}/s  eta {(len(todo) - n) / v / 60:.1f} min")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("select", "score"))
    p.add_argument("--dataset", default="twin")
    p.add_argument("--data", default="data")
    p.add_argument("--out-dir", default="runs/twin")
    p.add_argument("--zoom", action="store_true", help="select: rank with the enlarged-image scores included")
    p.add_argument("--model", default=None)
    p.add_argument("--cache", default="runs/twin/pair_twin.jsonl")
    p.add_argument("--max-side", type=int, default=768)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    {"select": select, "score": score}[a.cmd](a)
