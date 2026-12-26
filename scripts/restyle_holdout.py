"""Holdout with PAB2026-like wording: pool_ucc@h.json -> pool_ucc@s.json (same candidates, rewritten captions).

ucc captions are 99.7% "The image shows ..." VLM prose; only ~20% of the PAB2026 queries are. The rest is casual talk,
keyword lists, formal prose or reordered sentences. A caption scorer tuned on ucc could look better than it is, so the
fresh videos are also tested with rewritten captions. Casual / formal rewrites come from an LLM that sees the text only.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

STYLES = {"keep": 0.2, "casual": 0.3, "formal": 0.2, "keywords": 0.15, "shuffle": 0.15}
PROMPTS = {
    "casual": "Rewrite this image description the way a person would casually tell it to a friend: contractions, loose "
              "everyday wording, short sentences. Do not start with 'The image'. Keep every visual fact and add nothing. "
              "Answer with the rewrite only.\n\n",
    "formal": "Rewrite this image description in formal, elaborate written English with different vocabulary and sentence "
              "structure. Do not start with 'The image'. Keep every visual fact and add nothing. "
              "Answer with the rewrite only.\n\n",
}
STOP = set("a an the is are was were be being been of in on at to and or with by for from as that this these those there it its "
           "their his her they he she which who appears appear seems seem image shows show showing visible possibly while "
           "has have some also be can into".split())


def keywords(text: str, rng: random.Random) -> str:
    parts = []
    for s in re.split(r"[.,;]", text):
        w = [x for x in re.findall(r"[A-Za-z0-9'-]+", s.lower()) if x not in STOP]
        if w:
            parts.append(" ".join(w))
    return "   ".join(parts)


def shuffle(text: str, rng: random.Random) -> str:
    s = [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x]
    rng.shuffle(s)
    return " ".join(s)


def generate(model: str, prompts: list[str], bs: int) -> list[str]:
    import torch
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(model, padding_side="left")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lm, info = Qwen3VLForConditionalGeneration.from_pretrained(model, dtype=torch.bfloat16, output_loading_info=True)
    if info["missing_keys"]:
        raise RuntimeError("weights not loaded")
    lm = lm.to(dev).eval()
    out: list[str] = [""] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for b in range(0, len(order), bs):
        idx = order[b : b + bs]
        text = [tok.apply_chat_template([{"role": "user", "content": prompts[i]}], tokenize=False, add_generation_prompt=True)
                for i in idx]
        x = tok(text, return_tensors="pt", padding=True).to(dev)
        with torch.inference_mode():
            y = lm.generate(**x, max_new_tokens=170, do_sample=False)
        for i, t in zip(idx, tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)):
            out[i] = t.strip()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="runs/m5")
    p.add_argument("--model", required=True, help="local Qwen3-VL-Instruct folder")
    p.add_argument("--bs", type=int, default=48)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out_dir)
    recs = json.loads((out / "pool_ucc@h.json").read_text())["records"]
    if a.limit:
        recs = recs[: a.limit]
    rng = random.Random(0)
    style = rng.choices(list(STYLES), weights=list(STYLES.values()), k=len(recs))
    ask = [i for i, s in enumerate(style) if s in PROMPTS]
    new = dict(zip(ask, generate(a.model, [PROMPTS[style[i]] + recs[i]["caption_raw"] for i in ask], a.bs)))
    for i, (r, s) in enumerate(zip(recs, style)):
        cap = r["caption_raw"]
        text = {"keep": lambda: cap, "keywords": lambda: keywords(cap, rng), "shuffle": lambda: shuffle(cap, rng)}.get(
            s, lambda i=i: new[i])()
        r.update(style=s, caption_original=cap, caption_raw=text or cap, caption=(text or cap).lower())
    (out / "pool_ucc@s.json").write_text(json.dumps({"meta": {"styles": STYLES, "source": "pool_ucc@h.json"}, "records": recs}))
    print(Counter(style))
    for s in STYLES:
        r = next(x for x in recs if x["style"] == s)
        print(f"[{s}] {r['caption_raw'][:260]}")


if __name__ == "__main__":
    main()
