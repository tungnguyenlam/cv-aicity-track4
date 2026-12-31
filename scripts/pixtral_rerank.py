"""Zero-shot Pixtral-12B yes/no scores for the top candidates of the 8B reranker (resumable jsonl cache).

    python scripts/pixtral_rerank.py --dataset dev --out-dir runs/m7 --top 10      # -> pix_dev.jsonl

Prompt as in the public code of the 2026 Track 4 winner. The logit is max(yes tokens) - max(no tokens).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL = "mistral-experimental/pixtral-12b"
PROMPT = ('You are judging whether an image matches a text description of a person.\nDescription: "{cap}"\n'
          "Does this image show EXACTLY that person and situation — matching gender, clothing (color/type), the "
          "action/behavior, and the scene? Answer a single word: yes or no.")


def top_pairs(out: Path, name: str, rr: str, top: int) -> list[tuple[str, str, list[str]]]:
    """Per query the ``top`` images of the current method's score (0.9 reranker + 0.1 first stage), before matching."""
    from scripts.m7 import zrow
    from src.rerank.qwen_reranker import RerankScoreCache

    recs = json.loads((out / f"pool_{name}.json").read_text())["records"]
    c, res = RerankScoreCache(out / f"{rr}_{name}.jsonl")._entries, []
    for r in recs:
        ids = [x["gallery_id"] for x in r["candidates"]]
        s = 0.9 * zrow(np.array([[c[(r["query_id"], g)]["logit"] for g in ids]])) \
            + 0.1 * zrow(np.array([[x["s1_score"] for x in r["candidates"]]]))
        res.append((r["query_id"], r["caption_raw"], [ids[i] for i in np.argsort(-s[0], kind="stable")[:top]]))
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="dev")
    p.add_argument("--data", default="data")
    p.add_argument("--out-dir", default="runs/m7")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--rr", default="rr8", help="reranker cache that picks the candidates")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--max-side", type=int, default=768)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration

    from scripts.embed_qwen3vl import load_dataset
    from scripts.rerank_stage2 import ImageSource

    out = Path(a.out_dir)
    dst = out / f"pix_{a.dataset}.jsonl"
    done = set()
    if dst.exists():
        for line in dst.read_text().splitlines():
            e = json.loads(line)
            done.add((e["query_id"], e["gallery_id"]))
    todo = [(q, cap, [g for g in gs if (q, g) not in done]) for q, cap, gs in top_pairs(out, a.dataset, a.rr, a.top)]
    todo = [t for t in todo if t[2]]
    if a.limit:
        todo = todo[:: max(1, len(todo) // a.limit)][: a.limit]
    total = sum(len(t[2]) for t in todo)
    print(f"{a.dataset}: {len(todo)} queries, {total} pairs, {len(done)} cached", flush=True)
    if not todo:
        return
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    tok = proc.tokenizer
    ids = {w: sorted({t[0] for v in (w, w.capitalize(), f" {w}", f" {w.capitalize()}")
                      if len(t := tok.encode(v, add_special_tokens=False)) == 1}) for w in ("yes", "no")}
    print("answer tokens", {w: [(i, tok.decode([i])) for i in v] for w, v in ids.items()}, flush=True)
    src = ImageSource(load_dataset(a.dataset, Path(a.data))["images"])

    def build(i: int):
        q, cap, gs = todo[i]
        ims = [src(g) for g in gs]
        for im in ims:
            im.thumbnail((a.max_side, a.max_side))
        text = f"<s>[INST]{PROMPT.format(cap=cap)}\n[IMG][/INST]"
        return q, gs, [proc(text=text, images=[im], return_tensors="pt", add_special_tokens=False) for im in ims]

    dl = DataLoader(list(range(len(todo))), batch_size=None, num_workers=a.workers, collate_fn=build,
                    prefetch_factor=4 if a.workers else None)
    it = iter(dl)
    skip = ["lm_head", "vision_tower", "multi_modal_projector"]
    model = LlavaForConditionalGeneration.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)).eval()
    t0, n = time.time(), 0
    with dst.open("a") as f, torch.inference_mode():
        for k, (q, gs, xs) in enumerate(it):
            L = max(x["input_ids"].shape[1] for x in xs)
            pad = lambda t, v: torch.cat([t.new_full((1, L - t.shape[1]), v), t], 1)  # noqa: E731
            H, W = (max(x["pixel_values"].shape[d] for x in xs) for d in (-2, -1))
            px = torch.cat([torch.nn.functional.pad(x["pixel_values"], (0, W - x["pixel_values"].shape[-1],
                                                                        0, H - x["pixel_values"].shape[-2])) for x in xs])
            lo = model(input_ids=torch.cat([pad(x["input_ids"], tok.pad_token_id) for x in xs]).cuda(),
                       attention_mask=torch.cat([pad(x["attention_mask"], 0) for x in xs]).cuda(),
                       pixel_values=px.cuda().to(torch.bfloat16),
                       image_sizes=torch.cat([torch.as_tensor(x["image_sizes"]).reshape(1, 2) for x in xs]).cuda(),
                       logits_to_keep=1).logits[:, -1].float()
            y, z = lo[:, ids["yes"]].amax(1).tolist(), lo[:, ids["no"]].amax(1).tolist()
            if not np.isfinite(y + z).all():
                raise ValueError(f"non-finite logits for query {q}")
            if k == 0:
                print("first answers", [tok.decode([i]) for i in lo.argmax(1).tolist()], flush=True)
            for g, u, v in zip(gs, y, z):
                f.write(json.dumps({"query_id": q, "gallery_id": g, "logit": u - v, "prob": 1 / (1 + float(np.exp(v - u))),
                                    "yes_logit": u, "no_logit": v, "model_id": "pixtral-12b"}) + "\n")
            f.flush()
            n += len(gs)
            if k % 25 == 0 or n == total:
                r = n / (time.time() - t0)
                print(f"[{time.strftime('%H:%M:%S')}] {a.dataset}: {n}/{total} pairs  {r:.1f}/s  eta {(total - n) / r / 60:.1f} min  "
                      f"vram {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
