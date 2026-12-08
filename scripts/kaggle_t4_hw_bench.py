#!/usr/bin/env python3
"""
Zero-Upload Offline Kaggle Dual-T4 Hardware Profiler for ORTHO-CAS Proposal:
Measures exact NVIDIA Tesla T4 VRAM (GB), Dual-T4 throughput, FP16 stability,
and single/dual-image latency for:
  1) google/siglip2-so400m-patch14-384 (Kaggle model mirror)
  2) Qwen/Qwen3-VL-2B-Instruct (Kaggle model mirror)
"""

from __future__ import annotations

import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

OUT_DIR = Path("/kaggle/working/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_model_dir(pat: str) -> Path:
    root = Path("/kaggle/input")
    cands = [f.parent for f in root.rglob("config.json") if pat in str(f.parent).lower()]
    if not cands:
        raise FileNotFoundError(f"Model matching '{pat}' not found under /kaggle/input")
    cands.sort(key=lambda p: len(str(p)))
    return cands[0]


def main() -> None:
    report = {
        "gpus": [
            {"id": i, "name": torch.cuda.get_device_properties(i).name, "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 2)}
            for i in range(torch.cuda.device_count())
        ]
    }
    print("[SYS]", json.dumps(report, indent=2), flush=True)

    # 1) SigLIP2-SO400M-384 Dual-T4 benchmark
    siglip_dir = str(find_model_dir("siglip2"))
    img_proc = AutoImageProcessor.from_pretrained(siglip_dir)
    dummy_imgs = [Image.fromarray(np.random.randint(0, 255, (384, 384, 3), dtype=np.uint8)) for _ in range(64)]
    batch_pv = img_proc(images=dummy_imgs, return_tensors="pt")["pixel_values"]

    def siglip_worker(gpu_id: int, n_batches: int = 16):
        dev = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        m = AutoModel.from_pretrained(siglip_dir, dtype=torch.float16).to(dev).eval()
        pv = batch_pv.to(dev, dtype=torch.float16)
        with torch.no_grad():
            # warmup
            for _ in range(2):
                _ = m.get_image_features(pixel_values=pv)
            torch.cuda.synchronize(dev)
            t0 = time.time()
            for _ in range(n_batches):
                f = m.get_image_features(pixel_values=pv)
                if hasattr(f, "pooler_output"):
                    f = f.pooler_output
                _ = torch.nn.functional.normalize(f.float(), dim=-1)
            torch.cuda.synchronize(dev)
            dt = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated(dev) / 1e9
        del m, pv
        torch.cuda.empty_cache()
        return n_batches * 64, dt, peak_gb

    n_gpus = torch.cuda.device_count()
    t_all = time.time()
    with ThreadPoolExecutor(max_workers=n_gpus) as ex:
        res_list = list(ex.map(lambda g: siglip_worker(g, 16), range(n_gpus)))
    wall_dt = time.time() - t_all
    total_imgs = sum(r[0] for r in res_list)
    dual_ips = total_imgs / max(r[1] for r in res_list)
    single_ips = res_list[0][0] / res_list[0][1]
    peak_siglip_gb = max(r[2] for r in res_list)

    # Also time 1,978 x 36,773 GPU matmul
    G = torch.randn(36773, 1152, device="cuda:0", dtype=torch.float16)
    Q = torch.randn(1978, 1152, device="cuda:0", dtype=torch.float16)
    torch.cuda.synchronize()
    tm0 = time.time()
    for _ in range(10):
        _ = Q @ G.T
    torch.cuda.synchronize()
    matmul_ms = (time.time() - tm0) * 100.0
    del G, Q
    torch.cuda.empty_cache()

    report["siglip2_so400m_384_t4"] = {
        "gpus_used": n_gpus,
        "batch_size_per_gpu": 64,
        "peak_vram_gb_per_t4": round(peak_siglip_gb, 2),
        "single_t4_img_per_s": round(single_ips, 1),
        "dual_t4_img_per_s": round(dual_ips, 1),
        "projected_36773_gallery_encode_min_dual_t4": round((36773.0 / dual_ips) / 60.0, 2),
        "matmul_1978x36773_fp16_ms": round(matmul_ms, 2),
    }
    print("[SIGLIP2 T4]", json.dumps(report["siglip2_so400m_384_t4"], indent=2), flush=True)

    # 2) Qwen3-VL-2B-Instruct Single-T4 benchmark (FP16 overflow check -> BF16 if needed)
    qwen_dir = str(find_model_dir("qwen-3-vl"))
    dev = torch.device("cuda:0")
    proc = AutoProcessor.from_pretrained(qwen_dir)
    sample_q = (
        "A young man wearing a dark blue hoodie, black athletic pants, and white sneakers is "
        "walking quickly along a wet concrete sidewalk next to a busy city street when he suddenly "
        "slips on a puddle and falls backward onto the ground while dropping his backpack."
    )
    im_single = Image.fromarray(np.random.randint(0, 255, (384, 384, 3), dtype=np.uint8))
    im_sbs = Image.fromarray(np.random.randint(0, 255, (320, 640, 3), dtype=np.uint8))

    msgs_1 = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": im_single},
                {"type": "text", "text": f"Query: {sample_q}\nDoes this image match the query's person, scene, and action? Answer yes or no."},
            ],
        }
    ]
    msgs_2 = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": im_sbs},
                {"type": "text", "text": f"Query: {sample_q}\nLook at Image A (left) and Image B (right). Which image matches better? Reply A or B."},
            ],
        }
    ]
    inp_1 = proc.apply_chat_template(msgs_1, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(dev)
    inp_2 = proc.apply_chat_template(msgs_2, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(dev)

    qwen_results = {}
    for dt_name, dt in [("float16", torch.float16), ("bfloat16", torch.bfloat16)]:
        torch.cuda.reset_peak_memory_stats(dev)
        m = Qwen3VLForConditionalGeneration.from_pretrained(qwen_dir, dtype=dt).to(dev).eval()
        with torch.no_grad():
            out_probe = m(**inp_1).logits[0, -1].float()
            is_finite = bool(torch.isfinite(out_probe).all().item())
            # warmup + 20 passes for 1-image pointwise
            for _ in range(2):
                _ = m(**inp_1)
            torch.cuda.synchronize(dev)
            t0 = time.time()
            for _ in range(20):
                _ = m(**inp_1).logits[0, -1]
            torch.cuda.synchronize(dev)
            ms_1img = (time.time() - t0) * 1000.0 / 20.0

            # warmup + 20 passes for side-by-side duel
            for _ in range(2):
                _ = m(**inp_2)
            torch.cuda.synchronize(dev)
            t1 = time.time()
            for _ in range(20):
                _ = m(**inp_2).logits[0, -1]
            torch.cuda.synchronize(dev)
            ms_2img = (time.time() - t1) * 1000.0 / 20.0

        peak_gb = torch.cuda.max_memory_allocated(dev) / 1e9
        qwen_results[dt_name] = {
            "logits_finite_on_t4": is_finite,
            "peak_vram_gb_single_t4": round(peak_gb, 2),
            "pass2a_1img_384_ms": round(ms_1img, 1),
            "pass2b_sbs_640x320_ms": round(ms_2img, 1),
            "projected_7000_pass2a_min_single_t4": round(ms_1img * 7000 / 60000.0, 1),
            "projected_7000_pass2a_min_dual_t4": round(ms_1img * 7000 / 120000.0, 1),
            "projected_1000_pass2b_min_single_t4": round(ms_2img * 1000 / 60000.0, 1),
        }
        del m
        gc.collect()
        torch.cuda.empty_cache()

    report["qwen3_vl_2b_t4"] = qwen_results
    (OUT_DIR / "t4_hw_bench.json").write_text(json.dumps(report, indent=2))
    print("[QWEN3 T4]", json.dumps(qwen_results, indent=2), flush=True)


if __name__ == "__main__":
    main()
