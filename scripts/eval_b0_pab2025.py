"""Tier-2 real baseline: frozen SigLIP2 (B0) on labeled PAB2025 test (1,978 captions <-> 1,978 images).

GT comes from ``annotation/test/attr.json`` (``test/<i>.jpg`` + ``caption[0]``). Encoding mirrors
``scripts/colab_exp2b_real_test.py`` (HF image processor, ``padding="max_length", max_length=64``), so
this checks whether the B0 pipeline behind the PAB2026 submission is sound on real labeled data.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data/PAB2025")
    p.add_argument("--model-id", default="google/siglip2-so400m-patch14-384")
    p.add_argument("--out", default="runs/b0_pab2025/report.json")
    p.add_argument("--bs", type=int, default=16)
    args = p.parse_args()

    root = Path(args.root)
    rows = [json.loads(l) for l in (root / "annotation/test/attr.json").read_text().splitlines() if l.strip()]
    caps = [r["caption"][0] if isinstance(r["caption"], list) else r["caption"] for r in rows]
    imgs = [root / r["image"] for r in rows]
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if dev == "cuda" else torch.float32

    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(args.model_id, dtype=dtype).to(dev).eval()
    proc = AutoImageProcessor.from_pretrained(args.model_id, use_fast=True)
    tok = AutoTokenizer.from_pretrained(args.model_id)

    t0 = time.time()
    with torch.no_grad():
        T = []
        for i in range(0, len(caps), 64):
            b = tok(caps[i : i + 64], padding="max_length", truncation=True, max_length=64, return_tensors="pt").to(dev)
            f = model.get_text_features(**b)
            T.append(F.normalize(getattr(f, "pooler_output", f).float(), dim=-1).cpu())
        V = []
        for i in range(0, len(imgs), args.bs):
            pil = [Image.open(x).convert("RGB") for x in imgs[i : i + args.bs]]
            pv = proc(images=pil, return_tensors="pt")["pixel_values"].to(dev, dtype=dtype)
            f = model.get_image_features(pixel_values=pv)
            V.append(F.normalize(getattr(f, "pooler_output", f).float(), dim=-1).cpu())
            if (i // args.bs) % 20 == 0:
                print(f"images {i + len(pil)}/{len(imgs)}  {time.time() - t0:.0f}s", flush=True)
    T, V = torch.cat(T), torch.cat(V)
    sims = (T @ V.T).numpy()
    gt = np.arange(len(rows))
    ranks = (sims > sims[gt, gt][:, None]).sum(1)  # 0-based rank of the single positive
    is_anom = np.array([bool(r.get("anomaly")) for r in rows])
    def summ(m: np.ndarray) -> dict:
        r = ranks[m]
        return {"n": int(m.sum()), "mAP": float((1.0 / (r + 1)).mean() * 100), "R@1": float((r < 1).mean() * 100),
                "R@5": float((r < 5).mean() * 100), "R@10": float((r < 10).mean() * 100)}
    report = {"model_id": args.model_id, "device": dev, "dtype": str(dtype), "gallery": len(rows),
              "seconds": round(time.time() - t0, 1), "all": summ(np.ones(len(rows), bool)),
              "anomaly": summ(is_anom), "normal": summ(~is_anom),
              "mean_paired_cos": float(np.diag(sims).mean())}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    np.save(out.parent / "txt_embs.npy", T.numpy().astype(np.float16))
    np.save(out.parent / "img_embs.npy", V.numpy().astype(np.float16))
    print("REPORT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
