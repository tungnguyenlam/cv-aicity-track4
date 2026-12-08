#!/usr/bin/env python3
"""
Colab T4 CUDA runner for Exp 2B:
Real PAB2026 test-set (36,773 gallery + 1,978 queries) margin, collision,
long-query chunking, and latency audit with google/siglip2-so400m-patch14-384.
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

DATA_DIR = Path("/content/data")
GAL_DIR = DATA_DIR / "real_gallery_extracted"
OUT_DIR = Path("/content/out")
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "google/siglip2-so400m-patch14-384"
GALLERY_GDRIVE_ID = "1CIug1obwpdJXMOPdbHyxZvkXCCnps7nI"
QUERY_GDRIVE_ID = "1sVK8oixFVhoVXAgV5WQDkvr3-4V5WcSy"

BATCH_SIZE_IMG = 64
BATCH_SIZE_TXT = 64
HEARTBEAT_EVERY = 1600
CKPT_EVERY = 6400


def load_rgb(p: Path) -> Image.Image:
    return Image.open(p).convert("RGB")


def ensure_data() -> None:
    import gdown

    gal_zip = DATA_DIR / "gallery.zip"
    query_json = DATA_DIR / "query_text.json"

    if not query_json.exists() or query_json.stat().st_size == 0:
        print(f"[EXP2B] Downloading query_text.json via gdown ({QUERY_GDRIVE_ID})...", flush=True)
        gdown.download(id=QUERY_GDRIVE_ID, output=str(query_json), quiet=False)

    if not gal_zip.exists() or gal_zip.stat().st_size == 0:
        if not GAL_DIR.exists() or not any(GAL_DIR.iterdir()):
            print(f"[EXP2B] Downloading gallery.zip via gdown ({GALLERY_GDRIVE_ID})...", flush=True)
            gdown.download(id=GALLERY_GDRIVE_ID, output=str(gal_zip), quiet=False)

    if not GAL_DIR.exists() or not any(GAL_DIR.iterdir()):
        GAL_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with zipfile.ZipFile(gal_zip, "r") as zf:
            zf.extractall(GAL_DIR)
        print(f"[EXP2B] Unzipped gallery.zip in {time.time() - t0:.1f}s", flush=True)


def encode_token_batches(
    model: AutoModel,
    tok: AutoTokenizer,
    id_lists: list[list[int]],
    device: torch.device,
) -> np.ndarray:
    if not id_lists:
        return np.empty((0, 0), dtype=np.float32)
    embs = []
    with torch.no_grad():
        for i in range(0, len(id_lists), BATCH_SIZE_TXT):
            chunk = id_lists[i : i + BATCH_SIZE_TXT]
            padded = [ids[:64] + [tok.pad_token_id] * max(0, 64 - len(ids)) for ids in chunk]
            input_ids = torch.tensor(padded, dtype=torch.long, device=device)
            feat = model.get_text_features(input_ids=input_ids)
            if hasattr(feat, "pooler_output"):
                feat = feat.pooler_output
            feat = torch.nn.functional.normalize(feat.float(), dim=-1)
            embs.append(feat.cpu().numpy().astype(np.float32))
    return np.concatenate(embs, axis=0)


def compute_retrieval_metrics(
    txt_embs: np.ndarray,
    img_embs: np.ndarray,
    top_k: int = 12,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    t0 = time.time()
    sims = txt_embs.astype(np.float32) @ img_embs.astype(np.float32).T
    search_ms = (time.time() - t0) * 1000.0

    k = min(top_k, sims.shape[1])
    part_idx = np.argpartition(-sims, k, axis=1)[:, :k]
    part_scores = np.take_along_axis(sims, part_idx, axis=1)
    order = np.argsort(-part_scores, axis=1)
    topk_idx = np.take_along_axis(part_idx, order, axis=1)
    topk_scores = np.take_along_axis(part_scores, order, axis=1)

    top1_list = topk_idx[:, 0].tolist()
    top2_pairs = [(int(topk_idx[qi, 0]), int(topk_idx[qi, 1])) for qi in range(sims.shape[0])]
    margins_arr = topk_scores[:, 0] - topk_scores[:, 1]

    top1_counts = Counter(top1_list)
    top2_counts = Counter(c for pair in top2_pairs for c in pair)
    top1_collisions = sum(1 for c in top1_list if top1_counts[c] > 1)
    top1_in_other_top2 = sum(1 for c in top1_list if top2_counts[c] > 1)
    n_q = sims.shape[0]

    metrics = {
        "matmul_search_ms": round(search_ms, 1),
        "margin_quantiles": {
            f"p{p}": round(float(np.percentile(margins_arr, p)), 5)
            for p in [10, 25, 30, 35, 50, 75, 90]
        },
        "top1_unique_images": len(top1_counts),
        "top1_direct_collision_queries": top1_collisions,
        "top1_direct_collision_pct": round(100.0 * top1_collisions / n_q, 2),
        "top1_appears_in_other_top2_queries": top1_in_other_top2,
        "top1_appears_in_other_top2_pct": round(100.0 * top1_in_other_top2 / n_q, 2),
    }
    return metrics, margins_arr, topk_idx, topk_scores


def main() -> None:
    ensure_data()

    img_exts = {".jpg", ".jpeg", ".png", ".webp"}
    gal_paths = sorted(p for p in GAL_DIR.rglob("*") if p.is_file() and p.suffix.lower() in img_exts)
    rel_gal_paths = [str(p.relative_to(GAL_DIR)) for p in gal_paths]
    test_queries = [json.loads(line) for line in (DATA_DIR / "query_text.json").open() if line.strip()]
    q_caps = [q["caption"] for q in test_queries]
    print(f"[EXP2B] Real gallery={len(gal_paths)}, queries={len(q_caps)}", flush=True)

    assert torch.cuda.is_available(), "CUDA GPU is required for Colab Exp 2B"
    device = torch.device("cuda")
    gpu_model = torch.cuda.get_device_name(0)
    dtype = torch.float16
    print(f"[EXP2B] Device={gpu_model}, loading {MODEL_ID} in {dtype}...", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=False)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=dtype, local_files_only=False).to(device).eval()
    img_proc = AutoImageProcessor.from_pretrained(MODEL_ID, local_files_only=False, use_fast=True)

    # Verify first batch embeddings for NaN/Inf in fp16; fallback to fp32 if needed
    probe_imgs = [load_rgb(p) for p in gal_paths[: min(8, len(gal_paths))]]
    with torch.no_grad():
        pv_probe = img_proc(images=probe_imgs, return_tensors="pt")["pixel_values"].to(device, dtype=dtype)
        feat_probe = model.get_image_features(pixel_values=pv_probe)
        if hasattr(feat_probe, "pooler_output"):
            feat_probe = feat_probe.pooler_output
        norms = feat_probe.float().norm(dim=-1)
        has_bad = bool(torch.isnan(feat_probe).any() or torch.isinf(feat_probe).any() or not torch.isfinite(norms).all())

    if has_bad:
        print("[EXP2B WARN] NaN/Inf detected in fp16 probe; reloading model in float32!", flush=True)
        del model, feat_probe, pv_probe
        torch.cuda.empty_cache()
        dtype = torch.float32
        model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=dtype, local_files_only=False).to(device).eval()
        with torch.no_grad():
            pv_probe = img_proc(images=probe_imgs, return_tensors="pt")["pixel_values"].to(device, dtype=dtype)
            feat_probe = model.get_image_features(pixel_values=pv_probe)
            if hasattr(feat_probe, "pooler_output"):
                feat_probe = feat_probe.pooler_output
            norms = feat_probe.float().norm(dim=-1)
            assert not torch.isnan(feat_probe).any() and not torch.isinf(feat_probe).any()
            assert torch.isfinite(norms).all()
    print(f"[EXP2B] Probe OK (dtype={dtype}, norm_mean={norms.mean().item():.4f})", flush=True)

    emb_cache = OUT_DIR / "real_gallery_siglip2_embs.npy"
    ckpt_npy = OUT_DIR / "embs_ckpt.npy"
    ckpt_meta = OUT_DIR / "embs_ckpt_meta.json"

    if emb_cache.exists():
        img_embs = np.load(emb_cache)
        if img_embs.shape[0] == len(gal_paths):
            enc_s = 0.0
            print(f"[EXP2B] Loaded cached gallery embeddings: {img_embs.shape}", flush=True)
        else:
            img_embs = None
    else:
        img_embs = None

    if img_embs is None:
        done = 0
        prior_elapsed = 0.0
        embs_chunks: list[np.ndarray] = []

        if ckpt_npy.exists() and ckpt_meta.exists():
            meta = json.loads(ckpt_meta.read_text())
            done = int(meta["done_count"])
            prior_elapsed = float(meta["elapsed_s"])
            loaded_ckpt = np.load(ckpt_npy)
            if loaded_ckpt.shape[0] == done and done <= len(gal_paths):
                embs_chunks.append(loaded_ckpt)
                print(f"[EXP2B] Resuming gallery encoding from done_count={done} (prior {prior_elapsed:.1f}s)", flush=True)
            else:
                done = 0
                prior_elapsed = 0.0

        t0 = time.time()
        next_hb = ((done // HEARTBEAT_EVERY) + 1) * HEARTBEAT_EVERY
        next_ckpt = ((done // CKPT_EVERY) + 1) * CKPT_EVERY

        with ThreadPoolExecutor(max_workers=4) as pool, torch.no_grad():
            for i in range(done, len(gal_paths), BATCH_SIZE_IMG):
                batch_imgs = list(pool.map(load_rgb, gal_paths[i : i + BATCH_SIZE_IMG]))
                pv = img_proc(images=batch_imgs, return_tensors="pt")["pixel_values"].to(device, dtype=dtype)
                feat = model.get_image_features(pixel_values=pv)
                if hasattr(feat, "pooler_output"):
                    feat = feat.pooler_output
                feat = torch.nn.functional.normalize(feat.float(), dim=-1)
                embs_chunks.append(feat.cpu().numpy().astype(np.float16))
                done += pv.shape[0]

                if done >= next_hb or done == len(gal_paths):
                    torch.cuda.synchronize()
                    el = prior_elapsed + (time.time() - t0)
                    print(
                        f"[EXP2B IMG] {done}/{len(gal_paths)} ({done / el:.1f} img/s, elapsed {el:.1f}s)",
                        flush=True,
                    )
                    next_hb += HEARTBEAT_EVERY

                if done >= next_ckpt and done < len(gal_paths):
                    torch.cuda.synchronize()
                    el = prior_elapsed + (time.time() - t0)
                    merged = np.concatenate(embs_chunks, axis=0)
                    np.save(ckpt_npy, merged)
                    ckpt_meta.write_text(json.dumps({"done_count": done, "elapsed_s": el}))
                    embs_chunks = [merged]
                    print(f"[EXP2B CKPT] Saved checkpoint at {done} images ({el:.1f}s)", flush=True)
                    next_ckpt += CKPT_EVERY

        torch.cuda.synchronize()
        enc_s = prior_elapsed + (time.time() - t0)
        img_embs = np.concatenate(embs_chunks, axis=0)
        np.save(emb_cache, img_embs)
        if ckpt_npy.exists():
            ckpt_npy.unlink()
        if ckpt_meta.exists():
            ckpt_meta.unlink()
        print(f"[EXP2B] Saved gallery embeddings {img_embs.shape} in {enc_s:.1f}s", flush=True)

    # Encode all 1,978 queries in three modes
    full_ids = [tok(cap, truncation=False)["input_ids"] for cap in q_caps]
    tok_lens = [len(ids) for ids in full_ids]
    gt64_indices = [idx for idx, tl in enumerate(tok_lens) if tl > 64]
    print(f"[EXP2B TXT] Encoding {len(q_caps)} queries ({len(gt64_indices)} with >64 tokens)...", flush=True)

    # (a) standard_64tok
    std_list = []
    with torch.no_grad():
        for i in range(0, len(q_caps), BATCH_SIZE_TXT):
            batch = tok(
                q_caps[i : i + BATCH_SIZE_TXT],
                padding="max_length",
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(device)
            feat = model.get_text_features(**batch)
            if hasattr(feat, "pooler_output"):
                feat = feat.pooler_output
            feat = torch.nn.functional.normalize(feat.float(), dim=-1)
            std_list.append(feat.cpu().numpy().astype(np.float32))
    txt_std = np.concatenate(std_list, axis=0)

    # Encode [64:128] and [-64:] only for >64 token queries
    chunk2_ids = [full_ids[idx][64:128] for idx in gt64_indices]
    tail_ids = [full_ids[idx][-64:] for idx in gt64_indices]
    emb_chunk2 = encode_token_batches(model, tok, chunk2_ids, device)
    emb_tail = encode_token_batches(model, tok, tail_ids, device)

    txt_two_chunk = txt_std.copy()
    txt_head_tail = txt_std.copy()
    for pos, q_idx in enumerate(gt64_indices):
        head = txt_std[q_idx]
        c2 = 0.5 * head + 0.5 * emb_chunk2[pos]
        txt_two_chunk[q_idx] = c2 / np.linalg.norm(c2)

        ht = 0.6 * head + 0.4 * emb_tail[pos]
        txt_head_tail[q_idx] = ht / np.linalg.norm(ht)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Compute metrics for all 3 modes
    m_std, margins_std, topk_idx_std, topk_scores_std = compute_retrieval_metrics(txt_std, img_embs, top_k=12)
    m_two, margins_two, topk_idx_two, _ = compute_retrieval_metrics(txt_two_chunk, img_embs, top_k=2)
    m_ht, margins_ht, topk_idx_ht, _ = compute_retrieval_metrics(txt_head_tail, img_embs, top_k=2)

    top1_std = topk_idx_std[:, 0]
    top1_two = topk_idx_two[:, 0]
    top1_ht = topk_idx_ht[:, 0]

    gt64_mask = np.array([tl > 64 for tl in tok_lens], dtype=bool)
    n_gt64 = int(gt64_mask.sum())

    two_changed_all = int((top1_two != top1_std).sum())
    two_changed_gt64 = int((top1_two[gt64_mask] != top1_std[gt64_mask]).sum()) if n_gt64 > 0 else 0
    m_two["top1_changed_vs_standard_all_count"] = two_changed_all
    m_two["top1_changed_vs_standard_all_pct"] = round(100.0 * two_changed_all / len(q_caps), 2)
    m_two["top1_changed_vs_standard_gt64_count"] = two_changed_gt64
    m_two["top1_changed_vs_standard_gt64_pct"] = round(100.0 * two_changed_gt64 / n_gt64, 2) if n_gt64 > 0 else 0.0

    ht_changed_all = int((top1_ht != top1_std).sum())
    ht_changed_gt64 = int((top1_ht[gt64_mask] != top1_std[gt64_mask]).sum()) if n_gt64 > 0 else 0
    m_ht["top1_changed_vs_standard_all_count"] = ht_changed_all
    m_ht["top1_changed_vs_standard_all_pct"] = round(100.0 * ht_changed_all / len(q_caps), 2)
    m_ht["top1_changed_vs_standard_gt64_count"] = ht_changed_gt64
    m_ht["top1_changed_vs_standard_gt64_pct"] = round(100.0 * ht_changed_gt64 / n_gt64, 2) if n_gt64 > 0 else 0.0

    report = {
        "real_gallery_size": len(gal_paths),
        "real_query_size": len(q_caps),
        "queries_gt_64_tokens": n_gt64,
        "queries_gt_64_tokens_pct": round(100.0 * n_gt64 / len(q_caps), 2),
        "device": gpu_model,
        "dtype": str(dtype),
        "encode_time_s": round(enc_s, 1),
        "throughput_img_per_s": round(len(gal_paths) / enc_s, 1) if enc_s > 0 else None,
        "fp16_index_mb": round(img_embs.nbytes / 1e6, 2),
        **m_std,
        "two_chunk_128tok": m_two,
        "sliding_head_tail_64": m_ht,
    }
    (OUT_DIR / "exp2b_real_test_report.json").write_text(json.dumps(report, indent=2))
    print("[EXP2B SUMMARY]", json.dumps(report, indent=2), flush=True)

    candidates = []
    for qi, q_obj in enumerate(test_queries):
        candidates.append(
            {
                "query_idx": qi,
                "query_index": q_obj.get("query_index"),
                "caption": q_obj["caption"],
                "tok_len": tok_lens[qi],
                "change": q_obj.get("change"),
                "margin_64": round(float(margins_std[qi]), 6),
                "top12_paths_64": [rel_gal_paths[int(idx)] for idx in topk_idx_std[qi]],
                "top12_scores_64": [round(float(sc), 6) for sc in topk_scores_std[qi]],
                "margin_head_tail": round(float(margins_ht[qi]), 6),
                "top1_path_head_tail": rel_gal_paths[int(top1_ht[qi])],
            }
        )
    (OUT_DIR / "real_test_top12_candidates.json").write_text(json.dumps(candidates, indent=2))
    print(f"[EXP2B] Wrote {len(candidates)} candidate records to {OUT_DIR / 'real_test_top12_candidates.json'}", flush=True)


if __name__ == "__main__":
    main()
