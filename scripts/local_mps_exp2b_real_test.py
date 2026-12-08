#!/usr/bin/env python3
"""
Local Apple M4 MPS / CUDA runner for Exp 2B:
Real PAB2026 test-set (36,773 gallery + 1,978 queries) margin, collision & latency audit.
"""

from __future__ import annotations

import gc
import json
import os
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DATA_DIR = Path("data/audit")
GAL_DIR = DATA_DIR / "real_gallery_extracted"
OUT_DIR = Path("runs/exp2_siglip2_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ID = "google/siglip2-so400m-patch14-384"


def load_rgb(p: Path) -> Image.Image:
    return Image.open(p).convert("RGB")


def main() -> None:
    if not GAL_DIR.exists() or not any(GAL_DIR.iterdir()):
        GAL_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with zipfile.ZipFile(DATA_DIR / "gallery.zip", "r") as zf:
            zf.extractall(GAL_DIR)
        print(f"[EXP2B] Unzipped gallery.zip in {time.time()-t0:.1f}s", flush=True)

    img_exts = {".jpg", ".jpeg", ".png", ".webp"}
    gal_paths = sorted(p for p in GAL_DIR.rglob("*") if p.is_file() and p.suffix.lower() in img_exts)
    test_queries = [json.loads(l) for l in (DATA_DIR / "query_text.json").open() if l.strip()]
    q_caps = [q["caption"] for q in test_queries]
    print(f"[EXP2B] Real gallery={len(gal_paths)}, queries={len(q_caps)}", flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_ID, dtype=dtype, local_files_only=True).to(device).eval()

    emb_cache = OUT_DIR / "real_gallery_siglip2_embs.npy"
    if emb_cache.exists():
        img_embs = np.load(emb_cache)
        enc_s = 0.0
    else:
        img_proc = AutoImageProcessor.from_pretrained(MODEL_ID, local_files_only=True, use_fast=True)
        embs = []
        bs = 32
        t0 = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=4) as pool, torch.no_grad():
            for i in range(0, len(gal_paths), bs):
                batch_imgs = list(pool.map(load_rgb, gal_paths[i : i + bs]))
                pv = img_proc(images=batch_imgs, return_tensors="pt")["pixel_values"].to(device, dtype=dtype)
                feat = model.get_image_features(pixel_values=pv)
                if hasattr(feat, "pooler_output"):
                    feat = feat.pooler_output
                feat = torch.nn.functional.normalize(feat.float(), dim=-1)
                embs.append(feat.cpu().numpy().astype(np.float16))
                done += pv.shape[0]
                if done % 1600 == 0 or done == len(gal_paths):
                    if device.type == "mps":
                        torch.mps.synchronize()
                    el = time.time() - t0
                    print(f"[EXP2B IMG] {done}/{len(gal_paths)} ({done/el:.1f} img/s, elapsed {el:.1f}s)", flush=True)
        if device.type == "mps":
            torch.mps.synchronize()
        enc_s = time.time() - t0
        img_embs = np.concatenate(embs, axis=0)
        np.save(emb_cache, img_embs)

    txt_embs_list = []
    with torch.no_grad():
        for i in range(0, len(q_caps), 64):
            batch = tok(q_caps[i : i + 64], padding="max_length", truncation=True, max_length=64, return_tensors="pt").to(device)
            feat = model.get_text_features(**batch)
            if hasattr(feat, "pooler_output"):
                feat = feat.pooler_output
            feat = torch.nn.functional.normalize(feat.float(), dim=-1)
            txt_embs_list.append(feat.cpu().numpy().astype(np.float16))
    txt_embs = np.concatenate(txt_embs_list, axis=0)

    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    t_s0 = time.time()
    sims = txt_embs.astype(np.float32) @ img_embs.astype(np.float32).T
    search_ms = (time.time() - t_s0) * 1000.0

    top2_idx = np.argpartition(-sims, 2, axis=1)[:, :2]
    top1_list, top2_pairs, margins = [], [], []
    for qi in range(len(q_caps)):
        c0, c1 = int(top2_idx[qi, 0]), int(top2_idx[qi, 1])
        s0, s1 = float(sims[qi, c0]), float(sims[qi, c1])
        if s1 > s0:
            c0, c1 = c1, c0
            s0, s1 = s1, s0
        top1_list.append(c0)
        top2_pairs.append((c0, c1))
        margins.append(s0 - s1)

    top1_counts = Counter(top1_list)
    top2_counts = Counter(c for pair in top2_pairs for c in pair)
    top1_collisions = sum(1 for c in top1_list if top1_counts[c] > 1)
    top1_in_other_top2 = sum(1 for c in top1_list if top2_counts[c] > 1)
    margins_arr = np.array(margins)

    res = {
        "real_gallery_size": len(gal_paths),
        "real_query_size": len(q_caps),
        "device": str(device),
        "encode_time_s": round(enc_s, 1),
        "throughput_img_per_s": round(len(gal_paths) / enc_s, 1) if enc_s > 0 else None,
        "fp16_index_mb": round(img_embs.nbytes / 1e6, 2),
        "matmul_search_ms": round(search_ms, 1),
        "margin_quantiles": {
            f"p{p}": round(float(np.percentile(margins_arr, p)), 5) for p in [10, 25, 30, 35, 50, 75, 90]
        },
        "top1_unique_images": len(top1_counts),
        "top1_direct_collision_queries": top1_collisions,
        "top1_direct_collision_pct": round(100.0 * top1_collisions / len(q_caps), 2),
        "top1_appears_in_other_top2_queries": top1_in_other_top2,
        "top1_appears_in_other_top2_pct": round(100.0 * top1_in_other_top2 / len(q_caps), 2),
    }
    (OUT_DIR / "exp2b_real_test_report.json").write_text(json.dumps(res, indent=2))
    print("[EXP2B SUMMARY]", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
