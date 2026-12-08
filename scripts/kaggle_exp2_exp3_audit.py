#!/usr/bin/env python3
"""
Exp 2 & Exp 3 Micro-Experiments on Kaggle Dual-T4 for ORTHO-CAS Proposal:
  - Exp 1B: 10-shard PAB metadata & SigLIP2 exact 64-token truncation audit
  - Exp 2A: Zero-shot SigLIP2-SO400M-384 retrieval, counterfactual confusion & margin audit (imgs_0, ~13.6k images)
  - Exp 2B: Real PAB2026 test-set (36,773 gallery + 1,978 queries) margin, collision & latency audit
  - Exp 3 : Qwen3-VL-Reranker-2B (Pass 2A pointwise) vs Qwen3-VL-2B-Instruct (Pass 2B single-token visual duel)
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Keep heavy caches & temp downloads off /kaggle/working (20 GB output cap)
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

OUT_DIR = Path("/kaggle/working/results")
TMP_DATA = Path("/tmp/aicity_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DATA.mkdir(parents=True, exist_ok=True)


def run_cmd(cmd: list[str], check: bool = True) -> None:
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=check)


def install_deps() -> None:
    print("=== Installing / upgrading dependencies ===", flush=True)
    run_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-cache-dir",
            "--upgrade",
            "transformers>=4.57.0",
            "qwen-vl-utils>=0.0.14",
            "gdown",
            "accelerate",
            "pillow",
        ]
    )


def log_sys_info() -> dict:
    import torch

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "tmp_free_gb": round(shutil.disk_usage("/tmp").free / 1e9, 2),
        "working_free_gb": round(shutil.disk_usage("/kaggle/working").free / 1e9, 2),
    }
    import transformers

    info["transformers"] = transformers.__version__
    print("[SYS]", json.dumps(info, indent=2), flush=True)
    return info


DRIVE_IDS = {
    "imgs_0.json": "1Ve6HGwNokodR8IrvUFJvTM3K30t_YfMo",
    "imgs_1.json": "18jyoh5S7GxIldjmIKqNOTW3fDbogNqHp",
    "imgs_2.json": "1CN2UeiYdFIVEFAKWFM-LsZSaScmCSEaV",
    "imgs_3.json": "1SmzgXqIKtCOvNbj5jsVnDSTuK8gxqKU0",
    "imgs_4.json": "1v1uR0EDz3wTBbJRbUX3Ot2SrCJpbJHUS",
    "imgs_5.json": "13tIQ67uW1Xv-vtINOwH_D59E_NBq9fUx",
    "imgs_6.json": "1W2frR2zUs3TkBXk6JIgJSxUjKV7skivd",
    "imgs_7.json": "1hXNzqQeAE1uMZRqsF9HymvdzjuNFPqLt",
    "imgs_8.json": "1MOxQTp7JxDK3Jku8xy1G99M5kFoSBqxZ",
    "imgs_9.json": "1oUiGvqWIcGrEqYZhelRLuO0CWGXaEkSr",
    "imgs_0.zip": "12jOLDJDlhX1D1xrWKaC0WiTJSVkThcXt",
    "query_text.json": "1sVK8oixFVhoVXAgV5WQDkvr3-4V5WcSy",
    "query_index.txt": "1t2obcgcDSlMLlOXU-XTUW_E7ZQem2iQj",
    "gallery.zip": "1CIug1obwpdJXMOPdbHyxZvkXCCnps7nI",
}


def download_drive(name: str, dest_dir: Path = TMP_DATA) -> Path:
    import gdown

    out = dest_dir / name
    if out.exists() and out.stat().st_size > 1000:
        return out
    fid = DRIVE_IDS[name]
    print(f"[DL] {name} ({fid}) ...", flush=True)
    t0 = time.time()
    gdown.download(id=fid, output=str(out), quiet=True)
    if not out.exists() or out.stat().st_size < 100:
        raise RuntimeError(f"Failed to download {name} ({fid})")
    print(f"[DL] {name}: {out.stat().st_size / 1e6:.2f} MB in {time.time()-t0:.1f}s", flush=True)
    return out


def norm_str(s: str | None) -> str:
    return " ".join((s or "").strip().lower().split())


def run_exp1b_10shard_audit(siglip_tokenizer) -> dict:
    print("\n=== EXP 1B: 10-Shard Metadata + Exact SigLIP2 Tokenizer Audit ===", flush=True)
    for i in range(10):
        download_drive(f"imgs_{i}.json")
    qt_path = download_drive("query_text.json")
    download_drive("query_index.txt")

    total_rows = 0
    subdir_counts = Counter()
    cum_slots = set()
    cum_actions = set()
    cum_scenes = set()
    cum_strata = set()
    normal_actions = Counter()
    anomaly_actions = Counter()
    saturation = []

    imgs0_caps = []
    for i in range(10):
        rows = [json.loads(l) for l in (TMP_DATA / f"imgs_{i}.json").open() if l.strip()]
        total_rows += len(rows)
        for r in rows:
            parts = r["image"].split("/")
            sub, idx = parts[2], int(parts[3].split(".")[0])
            subdir_counts[sub] += 1
            cum_slots.add((sub, idx))
            sc = norm_str(r.get("scene"))
            act = norm_str(r.get("normal") if "normal" in r else r.get("anomaly"))
            if "normal" in r:
                normal_actions[act] += 1
            else:
                anomaly_actions[act] += 1
            cum_actions.add(act)
            cum_scenes.add(sc)
            cum_strata.add((act, sc))
            if i == 0:
                imgs0_caps.append(r["caption"])
        saturation.append(
            {
                "shards": i + 1,
                "cum_rows": total_rows,
                "unique_slots": len(cum_slots),
                "unique_actions": len(cum_actions),
                "unique_scenes": len(cum_scenes),
                "unique_strata": len(cum_strata),
            }
        )

    test_queries = [json.loads(l) for l in qt_path.open() if l.strip()]
    test_caps = [q["caption"] for q in test_queries]

    # Exact SigLIP2 tokenizer length check (no truncation!)
    train_lens = [len(siglip_tokenizer.encode(c, truncation=False)) for c in imgs0_caps]
    test_lens = [len(siglip_tokenizer.encode(c, truncation=False)) for c in test_caps]

    import numpy as np

    by_change = defaultdict(list)
    for q, tlen in zip(test_queries, test_lens):
        by_change[q.get("change", "NONE")].append(tlen > 64)

    all_actions = normal_actions + anomaly_actions
    res = {
        "shards_audited": 10,
        "total_rows": total_rows,
        "projected_75_shards": int(round(total_rows / 10.0 * 75)),
        "subdir_counts": dict(subdir_counts),
        "unique_prompt_slots_10_shards": len(cum_slots),
        "projected_gens_per_slot_75_shards": round((total_rows / 10.0 * 75) / max(len(cum_slots), 1), 1),
        "unique_actions_10_shards": len(cum_actions),
        "unique_scenes_10_shards": len(cum_scenes),
        "unique_strata_10_shards": len(cum_strata),
        "top_5_anomaly_actions": anomaly_actions.most_common(5),
        "falling_pct_of_anomalies": round(
            100.0 * anomaly_actions["falling"] / max(sum(anomaly_actions.values()), 1), 2
        ),
        "actions_le_5_in_10_shards": sum(1 for c in all_actions.values() if c <= 5),
        "saturation_curve": saturation,
        "siglip2_exact_tokenizer": {
            "max_pos_limit": 64,
            "train_shard0_mean_tok": round(float(np.mean(train_lens)), 1),
            "train_shard0_p90_tok": int(np.percentile(train_lens, 90)),
            "train_shard0_max_tok": int(np.max(train_lens)),
            "train_shard0_gt64_pct": round(100.0 * float(np.mean([l > 64 for l in train_lens])), 2),
            "test_mean_tok": round(float(np.mean(test_lens)), 1),
            "test_p90_tok": int(np.percentile(test_lens, 90)),
            "test_max_tok": int(np.max(test_lens)),
            "test_gt64_pct": round(100.0 * float(np.mean([l > 64 for l in test_lens])), 2),
            "test_gt64_pct_by_change": {
                k: round(100.0 * float(np.mean(v)), 1) for k, v in sorted(by_change.items())
            },
        },
    }
    print("[EXP1B]", json.dumps(res["siglip2_exact_tokenizer"], indent=2), flush=True)
    return res


def extract_and_index_zip(zip_path: Path, dst_dir: Path) -> dict[str, Path]:
    if not dst_dir.exists() or not any(dst_dir.iterdir()):
        dst_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dst_dir)
        print(f"[UNZIP] {zip_path.name} -> {dst_dir} in {time.time()-t0:.1f}s", flush=True)

    # Index all image files by multiple relative keys (stem without extension too)
    img_exts = {".jpg", ".jpeg", ".png", ".webp"}
    lookup: dict[str, Path] = {}
    all_imgs: list[Path] = []
    for p in dst_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in img_exts:
            all_imgs.append(p)
            rel = p.relative_to(dst_dir).as_posix()
            lookup[rel] = p
            lookup[str(Path(rel).with_suffix(""))] = p
            # Also key by last 2 parts: e.g. goal/0
            parts = p.parts
            if len(parts) >= 2:
                lookup[f"{parts[-2]}/{p.stem}"] = p
            lookup[p.stem] = p
    print(f"[INDEX] Found {len(all_imgs)} extracted images in {dst_dir}", flush=True)
    return lookup


def resolve_row_image(img_field: str, lookup: dict[str, Path]) -> Path | None:
    # img_field e.g. "train/imgs_0/goal/0.jpg"
    p = Path(img_field)
    candidates = [
        img_field,
        str(p.with_suffix("")),
        f"{p.parent.name}/{p.stem}",
    ]
    for c in candidates:
        if c in lookup:
            return lookup[c]
    return None


def encode_images_dual_gpu(
    model_id: str,
    image_paths: list[Path],
    batch_size: int = 64,
) -> tuple["np.ndarray", float, float]:
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoProcessor

    n_gpus = torch.cuda.device_count()
    n = len(image_paths)
    t0 = time.time()

    class ImgDS(Dataset):
        def __init__(self, paths):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            im = Image.open(self.paths[idx]).convert("RGB")
            return im

    def worker(gpu_id: int, subset_paths: list[Path]):
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.reset_peak_memory_stats(device)
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()

        def collate(imgs):
            return processor(images=imgs, return_tensors="pt")

        dl = DataLoader(
            ImgDS(subset_paths),
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            collate_fn=collate,
            pin_memory=True,
        )
        embs = []
        with torch.no_grad():
            for batch in dl:
                pv = batch["pixel_values"].to(device, dtype=torch.float16, non_blocking=True)
                feat = model.get_image_features(pixel_values=pv)
                if hasattr(feat, "pooler_output"):
                    feat = feat.pooler_output
                feat = torch.nn.functional.normalize(feat.float(), dim=-1)
                embs.append(feat.cpu().numpy().astype(np.float16))
        peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
        del model
        torch.cuda.empty_cache()
        return np.concatenate(embs, axis=0), peak_gb

    if n_gpus >= 2 and n >= 500:
        mid = n // 2
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(worker, 0, image_paths[:mid])
            f1 = ex.submit(worker, 1, image_paths[mid:])
            e0, p0 = f0.result()
            e1, p1 = f1.result()
        all_embs = np.concatenate([e0, e1], axis=0)
        peak_gb = max(p0, p1)
    else:
        all_embs, peak_gb = worker(0, image_paths)

    elapsed = time.time() - t0
    return all_embs, elapsed, peak_gb


def encode_texts_siglip(model_id: str, texts: list[str], batch_size: int = 128) -> "np.ndarray":
    import numpy as np
    import torch
    from transformers import AutoModel, AutoProcessor

    device = torch.device("cuda:0")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()

    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            # SigLIP2 recommends padding="max_length", max_length=64, truncation=True
            inp = processor(
                text=chunk,
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            feat = model.get_text_features(**inp)
            if hasattr(feat, "pooler_output"):
                feat = feat.pooler_output
            feat = torch.nn.functional.normalize(feat.float(), dim=-1)
            embs.append(feat.cpu().numpy().astype(np.float16))
    del model
    torch.cuda.empty_cache()
    return np.concatenate(embs, axis=0)


def run_exp2a_labeled_audit(model_id: str, siglip_tokenizer) -> tuple[dict, list[dict]]:
    import numpy as np
    import torch

    print("\n=== EXP 2A: Zero-Shot SigLIP2-SO400M-384 on Labeled imgs_0 Shard ===", flush=True)
    zip_path = download_drive("imgs_0.zip")
    img_dir = TMP_DATA / "imgs_0_extracted"
    lookup = extract_and_index_zip(zip_path, img_dir)
    zip_path.unlink(missing_ok=True)

    raw_rows = [json.loads(l) for l in (TMP_DATA / "imgs_0.json").open() if l.strip()]
    # Deduplicate by resolved path
    seen_paths = set()
    rows = []
    paths = []
    for r in raw_rows:
        p = resolve_row_image(r["image"], lookup)
        if p is not None and p not in seen_paths:
            seen_paths.add(p)
            parts = r["image"].split("/")
            r["_sub"] = parts[2]
            r["_idx"] = int(parts[3].split(".")[0])
            r["_action"] = norm_str(r.get("normal") if "normal" in r else r.get("anomaly"))
            r["_scene"] = norm_str(r.get("scene"))
            r["_tok_len"] = len(siglip_tokenizer.encode(r["caption"], truncation=False))
            r["_path"] = str(p)
            rows.append(r)
            paths.append(p)

    print(f"[EXP2A] Matched {len(rows)}/{len(raw_rows)} images in imgs_0", flush=True)
    assert len(rows) > 5000, f"Too few matched images: {len(rows)}"

    img_embs, enc_s, peak_vram_gb = encode_images_dual_gpu(model_id, paths, batch_size=64)
    txt_embs = encode_texts_siglip(model_id, [r["caption"] for r in rows], batch_size=128)
    print(
        f"[EXP2A] Encoded {len(rows)} imgs in {enc_s:.1f}s ({len(rows)/enc_s:.1f} img/s), peak VRAM={peak_vram_gb:.2f} GB, index={img_embs.nbytes/1e6:.1f} MB",
        flush=True,
    )

    # Stratified 2,000-query evaluation against ALL N gallery images in imgs_0
    rng = np.random.default_rng(42)
    by_sub = defaultdict(list)
    for gi, r in enumerate(rows):
        by_sub[r["_sub"]].append(gi)
    q_indices = []
    for sub, target_n in [("goal", 750), ("full", 750), ("wentwrong", 500)]:
        pool = by_sub[sub]
        take = min(target_n, len(pool))
        q_indices.extend(rng.choice(pool, size=take, replace=False).tolist())
    q_indices = sorted(q_indices)

    # Compute full similarity matrix on GPU in FP32 for exactness
    t_search0 = time.time()
    G_t = torch.from_numpy(img_embs.astype(np.float32)).cuda()
    Q_t = torch.from_numpy(txt_embs[q_indices].astype(np.float32)).cuda()
    sims = (Q_t @ G_t.T).cpu().numpy()  # (2000, N)
    search_ms = (time.time() - t_search0) * 1000.0

    # Retrieval metrics + margin analysis + error breakdown
    ranks = []
    margins = []
    top12_lists = []
    err_diff_action = 0
    err_same_action = 0
    err_total = 0

    for qi, gi in enumerate(q_indices):
        row_s = sims[qi]
        order = np.argsort(-row_s)
        gt_rank = int(np.where(order == gi)[0][0]) + 1
        ranks.append(gt_rank)
        m12 = float(row_s[order[0]] - row_s[order[1]])
        margins.append(m12)
        top12_lists.append(order[:12].tolist())
        if gt_rank > 1:
            err_total += 1
            if rows[order[0]]["_action"] != rows[gi]["_action"]:
                err_diff_action += 1
            else:
                err_same_action += 1

    ranks_arr = np.array(ranks)
    margins_arr = np.array(margins)

    def calc_metrics(r_arr: np.ndarray) -> dict:
        if len(r_arr) == 0:
            return {"n": 0}
        return {
            "n": int(len(r_arr)),
            "R@1": round(100.0 * float(np.mean(r_arr <= 1)), 2),
            "R@5": round(100.0 * float(np.mean(r_arr <= 5)), 2),
            "R@10": round(100.0 * float(np.mean(r_arr <= 10)), 2),
            "R@12": round(100.0 * float(np.mean(r_arr <= 12)), 2),
            "mAP": round(100.0 * float(np.mean(1.0 / r_arr)), 2),  # 1 positive per query => AP = 1/rank
        }

    # Truncation impact (>64 tokens vs <=64 tokens)
    q_tok_lens = np.array([rows[gi]["_tok_len"] for gi in q_indices])
    trunc_mask = q_tok_lens > 64

    # Margin routing analysis: if we route bottom X% lowest margin queries
    margin_routing = {}
    recoverable_mask = (ranks_arr > 1) & (ranks_arr <= 12)
    total_missed = int(np.sum(ranks_arr > 1))
    total_recov = int(np.sum(recoverable_mask))
    for pct in [20, 25, 30, 35, 50]:
        thr = float(np.percentile(margins_arr, pct))
        routed = margins_arr <= thr
        unrouted = ~routed
        margin_routing[f"route_bottom_{pct}pct"] = {
            "margin_threshold": round(thr, 5),
            "routed_R@1": round(100.0 * float(np.mean(ranks_arr[routed] == 1)), 2),
            "unrouted_R@1": round(100.0 * float(np.mean(ranks_arr[unrouted] == 1)), 2),
            "pct_of_all_R1_errors_captured": round(
                100.0 * float(np.sum((ranks_arr > 1) & routed)) / max(total_missed, 1), 2
            ),
            "pct_of_top12_recoverable_errors_captured": round(
                100.0 * float(np.sum(recoverable_mask & routed)) / max(total_recov, 1), 2
            ),
        }

    # Mined Visual Hard-Negative Counterfactual Confusion Audit (Pillar 1 justification!)
    # For each query i in q_indices, find the most visually similar image j with a DIFFERENT action
    Q_img_t = torch.from_numpy(img_embs[q_indices].astype(np.float32)).cuda()
    vis_sims = (Q_img_t @ G_t.T).cpu().numpy()  # (2000, N)
    actions_all = [r["_action"] for r in rows]

    cf_strict_flip = 0
    cf_near_002 = 0
    cf_near_005 = 0
    cf_vis_sim_vals = []
    for qi, gi in enumerate(q_indices):
        my_act = actions_all[gi]
        # Top-30 visually closest images to find closest different-action neighbor
        top_vis = np.argpartition(-vis_sims[qi], 50)[:50]
        top_vis = top_vis[np.argsort(-vis_sims[qi, top_vis])]
        hard_j = None
        for cand in top_vis:
            if cand != gi and actions_all[cand] != my_act:
                hard_j = int(cand)
                break
        if hard_j is None:
            continue
        cf_vis_sim_vals.append(float(vis_sims[qi, hard_j]))
        s_pos = float(sims[qi, gi])
        s_hard = float(sims[qi, hard_j])
        if s_hard >= s_pos:
            cf_strict_flip += 1
        if s_hard >= s_pos - 0.02:
            cf_near_002 += 1
        if s_hard >= s_pos - 0.05:
            cf_near_005 += 1

    # Also check top-1 collision rate on these 2,000 queries
    top1_preds = [lst[0] for lst in top12_lists]
    top1_counts = Counter(top1_preds)
    collided_queries = sum(1 for p in top1_preds if top1_counts[p] > 1)

    # Prepare 100 routed low-margin queries (GT in top-12) for Exp 3!
    # Pick the 100 lowest-margin queries whose GT is in top-12 (includes both Stage-1 misses AND low-margin hits!)
    in_top12_qis = [qi for qi in range(len(q_indices)) if ranks[qi] <= 12]
    in_top12_qis.sort(key=lambda qi: margins[qi])
    exp3_qis = in_top12_qis[:100]
    exp3_cases = []
    for qi in exp3_qis:
        gi = q_indices[qi]
        cands = top12_lists[qi]
        exp3_cases.append(
            {
                "qi": qi,
                "gt_gallery_idx": gi,
                "gt_rank_stage1": ranks[qi],
                "stage1_margin": margins[qi],
                "caption": rows[gi]["caption"],
                "gt_action": rows[gi]["_action"],
                "gt_sub": rows[gi]["_sub"],
                "tok_len": rows[gi]["_tok_len"],
                "cand_indices": cands,
                "cand_paths": [rows[c]["_path"] for c in cands],
                "cand_scores_stage1": [float(sims[qi, c]) for c in cands],
                "cand_actions": [rows[c]["_action"] for c in cands],
            }
        )

    del G_t, Q_t, Q_img_t, sims, vis_sims, img_embs, txt_embs
    gc.collect()
    torch.cuda.empty_cache()

    n_cf = max(len(cf_vis_sim_vals), 1)
    summary = {
        "model": model_id,
        "gallery_size": len(rows),
        "query_size": len(q_indices),
        "encode_time_s": round(enc_s, 1),
        "throughput_img_per_s": round(len(rows) / enc_s, 1),
        "peak_vram_gb_per_t4": round(peak_vram_gb, 2),
        "fp16_index_mb_for_13k": round(len(rows) * 1152 * 2 / 1e6, 2),
        "projected_fp16_index_mb_for_36773": round(36773 * 1152 * 2 / 1e6, 2),
        "gpu_matmul_search_2000x13k_ms": round(search_ms, 1),
        "overall_metrics": calc_metrics(ranks_arr),
        "by_truncation": {
            "le_64_tokens": calc_metrics(ranks_arr[~trunc_mask]),
            "gt_64_tokens": calc_metrics(ranks_arr[trunc_mask]),
        },
        "stage1_error_action_breakdown": {
            "total_r1_errors": err_total,
            "wrong_top1_has_different_action_pct": round(100.0 * err_diff_action / max(err_total, 1), 2),
            "wrong_top1_has_same_action_pct": round(100.0 * err_same_action / max(err_total, 1), 2),
        },
        "mined_visual_counterfactual_confusion": {
            "n_pairs": len(cf_vis_sim_vals),
            "mean_visual_cosine_sim": round(float(np.mean(cf_vis_sim_vals)), 3),
            "strict_flip_pct_shard_ge_spos": round(100.0 * cf_strict_flip / n_cf, 2),
            "confused_margin_002_pct": round(100.0 * cf_near_002 / n_cf, 2),
            "confused_margin_005_pct": round(100.0 * cf_near_005 / n_cf, 2),
        },
        "margin_quantiles": {
            f"p{p}": round(float(np.percentile(margins_arr, p)), 5) for p in [10, 25, 30, 35, 50, 75, 90]
        },
        "margin_routing_analysis": margin_routing,
        "top1_collision_queries_pct": round(100.0 * collided_queries / len(q_indices), 2),
    }
    print("[EXP2A SUMMARY]", json.dumps(summary, indent=2), flush=True)
    return summary, exp3_cases


def run_exp2b_real_test_audit(model_id: str) -> dict:
    import numpy as np
    import torch

    print("\n=== EXP 2B: Real PAB2026 Test-Set Margin & Collision Audit ===", flush=True)
    try:
        free_gb = shutil.disk_usage("/tmp").free / 1e9
        print(f"[EXP2B] /tmp free: {free_gb:.1f} GB", flush=True)
        if free_gb < 10.0:
            return {"skipped": True, "reason": f"Low /tmp space: {free_gb:.1f} GB"}

        gal_zip = download_drive("gallery.zip")
        gal_dir = TMP_DATA / "real_gallery"
        gal_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with zipfile.ZipFile(gal_zip, "r") as zf:
            zf.extractall(gal_dir)
        gal_zip.unlink(missing_ok=True)
        print(f"[EXP2B] Unzipped gallery.zip in {time.time()-t0:.1f}s", flush=True)

        img_exts = {".jpg", ".jpeg", ".png", ".webp"}
        gal_paths = sorted(p for p in gal_dir.rglob("*") if p.is_file() and p.suffix.lower() in img_exts)
        print(f"[EXP2B] Real gallery count: {len(gal_paths)}", flush=True)

        test_queries = [json.loads(l) for l in (TMP_DATA / "query_text.json").open() if l.strip()]
        q_caps = [q["caption"] for q in test_queries]

        img_embs, enc_s, peak_vram_gb = encode_images_dual_gpu(model_id, gal_paths, batch_size=64)
        txt_embs = encode_texts_siglip(model_id, q_caps, batch_size=128)

        t_s0 = time.time()
        G_t = torch.from_numpy(img_embs.astype(np.float32)).cuda()
        Q_t = torch.from_numpy(txt_embs.astype(np.float32)).cuda()
        sims = (Q_t @ G_t.T).cpu().numpy()
        search_ms = (time.time() - t_s0) * 1000.0

        top2_idx = np.argpartition(-sims, 2, axis=1)[:, :2]
        top1_list = []
        top2_set_list = []
        margins = []
        for qi in range(len(q_caps)):
            c0, c1 = int(top2_idx[qi, 0]), int(top2_idx[qi, 1])
            s0, s1 = float(sims[qi, c0]), float(sims[qi, c1])
            if s1 > s0:
                c0, c1 = c1, c0
                s0, s1 = s1, s0
            top1_list.append(c0)
            top2_set_list.append((c0, c1))
            margins.append(s0 - s1)

        top1_counts = Counter(top1_list)
        top2_counts = Counter(c for pair in top2_set_list for c in pair)
        top1_collisions = sum(1 for c in top1_list if top1_counts[c] > 1)
        top1_in_other_top2 = sum(1 for c in top1_list if top2_counts[c] > 1)
        margins_arr = np.array(margins)

        res = {
            "real_gallery_size": len(gal_paths),
            "real_query_size": len(q_caps),
            "encode_time_s": round(enc_s, 1),
            "throughput_img_per_s": round(len(gal_paths) / enc_s, 1),
            "peak_vram_gb_per_t4": round(peak_vram_gb, 2),
            "fp16_index_mb": round(img_embs.nbytes / 1e6, 2),
            "gpu_matmul_search_ms": round(search_ms, 1),
            "margin_quantiles": {
                f"p{p}": round(float(np.percentile(margins_arr, p)), 5) for p in [10, 25, 30, 35, 50, 75, 90]
            },
            "top1_unique_images": len(top1_counts),
            "top1_direct_collision_queries": top1_collisions,
            "top1_direct_collision_pct": round(100.0 * top1_collisions / len(q_caps), 2),
            "top1_appears_in_other_top2_queries": top1_in_other_top2,
            "top1_appears_in_other_top2_pct": round(100.0 * top1_in_other_top2 / len(q_caps), 2),
        }
        print("[EXP2B SUMMARY]", json.dumps(res, indent=2), flush=True)

        # Clean up real gallery immediately to keep /tmp spacious for Qwen3-VL
        shutil.rmtree(gal_dir, ignore_errors=True)
        del G_t, Q_t, sims, img_embs, txt_embs
        gc.collect()
        torch.cuda.empty_cache()
        return res
    except Exception as e:
        print(f"[EXP2B WARN] Skipped due to error: {e}", flush=True)
        return {"skipped": True, "reason": str(e)}


def make_side_by_side(path_a: str, path_b: str, tile_size: int = 336):
    from PIL import Image, ImageDraw

    def prep(p: str, label: str):
        im = Image.open(p).convert("RGB")
        im.thumbnail((tile_size, tile_size))
        canvas = Image.new("RGB", (tile_size, tile_size + 28), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 6), label, fill=(10, 10, 10))
        x_off = (tile_size - im.width) // 2
        y_off = 28 + (tile_size - im.height) // 2
        canvas.paste(im, (x_off, y_off))
        return canvas

    ca = prep(path_a, "Image A")
    cb = prep(path_b, "Image B")
    out = Image.new("RGB", (tile_size * 2 + 8, tile_size + 28), (30, 30, 30))
    out.paste(ca, (0, 0))
    out.paste(cb, (tile_size + 8, 0))
    return out


def run_exp3_reranker_and_duel(exp3_cases: list[dict]) -> dict:
    import numpy as np
    import torch
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    print(f"\n=== EXP 3: Qwen3-VL-Reranker-2B (Pass 2A) + Pairwise Duel (Pass 2B) on {len(exp3_cases)} Hard Routed Queries ===", flush=True)
    device = torch.device("cuda:0")

    # ---------------- PASS 2A: Qwen/Qwen3-VL-Reranker-2B ----------------
    reranker_id = "Qwen/Qwen3-VL-Reranker-2B"
    instruct = (
        "Retrieve the pedestrian image that accurately matches the query's "
        "person appearance, scene, and specific normal or anomalous action."
    )
    max_pixels = 384 * 384
    min_pixels = 128 * 128

    def load_reranker(dtype):
        torch.cuda.reset_peak_memory_stats(device)
        t_load = time.time()
        proc = AutoProcessor.from_pretrained(reranker_id, padding_side="left")
        lm_mod = Qwen3VLForConditionalGeneration.from_pretrained(
            reranker_id, torch_dtype=dtype
        ).to(device).eval()
        tok_yes = proc.tokenizer.get_vocab()["yes"]
        tok_no = proc.tokenizer.get_vocab()["no"]
        wd = (lm_mod.lm_head.weight.data[tok_yes] - lm_mod.lm_head.weight.data[tok_no]).float().to(device)
        bb = lm_mod.model
        del lm_mod.lm_head
        torch.cuda.empty_cache()
        print(f"[PASS2A] Loaded {reranker_id} ({dtype}) in {time.time()-t_load:.1f}s", flush=True)
        return proc, lm_mod, bb, wd

    def score_reranker_one(proc, bb, wd, q_text: str, img_path: str) -> tuple[float, float]:
        im = Image.open(img_path).convert("RGB")
        msgs = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".',
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<Instruct>: " + instruct},
                    {"type": "text", "text": "<Query>:"},
                    {"type": "text", "text": q_text},
                    {"type": "text", "text": "\n<Document>:"},
                    {
                        "type": "image",
                        "image": im,
                        "min_pixels": min_pixels,
                        "max_pixels": max_pixels,
                    },
                ],
            },
        ]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(msgs, image_patch_size=16)
        inputs = proc(
            text=[text],
            images=images,
            videos=videos,
            padding=True,
            do_resize=False,
            return_tensors="pt",
        ).to(device)
        t0 = time.time()
        with torch.no_grad():
            h = bb(**inputs).last_hidden_state[:, -1].float()
            logit = float((h @ wd).item())
        torch.cuda.synchronize(device)
        return logit, (time.time() - t0) * 1000.0

    rerank_dtype = torch.float16
    processor, lm, backbone, w_diff = load_reranker(rerank_dtype)
    # 1-sample FP16 overflow sanity check -> auto-fallback to bfloat16 if NaN/Inf
    probe_logit, _ = score_reranker_one(processor, backbone, w_diff, exp3_cases[0]["caption"], exp3_cases[0]["cand_paths"][0])
    if not np.isfinite(probe_logit):
        print("[PASS2A WARN] FP16 overflow detected on T4; reloading in bfloat16...", flush=True)
        del backbone, lm, processor, w_diff
        gc.collect()
        torch.cuda.empty_cache()
        rerank_dtype = torch.bfloat16
        processor, lm, backbone, w_diff = load_reranker(rerank_dtype)

    pass2a_latencies = []
    pass2a_nan_count = 0
    pass2a_scores_all = []
    pass2a_logits_all = []

    for ci, case in enumerate(exp3_cases):
        q_text = case["caption"]
        q_scores = []
        q_logits = []
        for img_path in case["cand_paths"]:
            logit, lat_ms = score_reranker_one(processor, backbone, w_diff, q_text, img_path)
            pass2a_latencies.append(lat_ms)
            if not np.isfinite(logit):
                pass2a_nan_count += 1
                logit = 0.0
            q_logits.append(logit)
            q_scores.append(float(1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))))

        pass2a_logits_all.append(q_logits)
        pass2a_scores_all.append(q_scores)
        if (ci + 1) % 25 == 0:
            print(f"[PASS2A] Scored {ci+1}/{len(exp3_cases)} queries ({np.mean(pass2a_latencies):.1f} ms/pass)", flush=True)

    peak_vram_2a = torch.cuda.max_memory_allocated(device) / 1e9
    del backbone, lm, processor, w_diff
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate Stage-1 vs Pass-2A-only vs Blend on the 100 routed queries
    def eval_ranking(scores_list: list[list[float]], subset_mask: list[bool] | None = None) -> dict:
        r1 = 0
        mrr = 0.0
        n = 0
        for idx, (case, sc) in enumerate(zip(exp3_cases, scores_list)):
            if subset_mask is not None and not subset_mask[idx]:
                continue
            gt_pos = case["cand_indices"].index(case["gt_gallery_idx"])
            order = np.argsort(-np.array(sc))
            rk = int(np.where(order == gt_pos)[0][0]) + 1
            r1 += int(rk == 1)
            mrr += 1.0 / rk
            n += 1
        return {
            "n": n,
            "R@1": round(100.0 * r1 / max(n, 1), 2),
            "mAP_within_top12": round(100.0 * mrr / max(n, 1), 2),
        }

    s1_scores = [c["cand_scores_stage1"] for c in exp3_cases]
    missed_mask = [c["gt_rank_stage1"] > 1 for c in exp3_cases]
    hit_mask = [c["gt_rank_stage1"] == 1 for c in exp3_cases]

    # Z-score blend (Stage-1 + Pass 2A) per query
    blend_scores = []
    for s1, s2 in zip(s1_scores, pass2a_logits_all):
        a1 = (np.array(s1) - np.mean(s1)) / (np.std(s1) + 1e-6)
        a2 = (np.array(s2) - np.mean(s2)) / (np.std(s2) + 1e-6)
        blend_scores.append((0.35 * a1 + 0.65 * a2).tolist())

    # Count fixes vs regressions
    fixes_2a, regr_2a = 0, 0
    fixes_bl, regr_bl = 0, 0
    for case, s2, sb in zip(exp3_cases, pass2a_logits_all, blend_scores):
        gt_pos = case["cand_indices"].index(case["gt_gallery_idx"])
        was_ok = case["gt_rank_stage1"] == 1
        ok_2a = int(np.argmax(s2)) == gt_pos
        ok_bl = int(np.argmax(sb)) == gt_pos
        if (not was_ok) and ok_2a:
            fixes_2a += 1
        if was_ok and (not ok_2a):
            regr_2a += 1
        if (not was_ok) and ok_bl:
            fixes_bl += 1
        if was_ok and (not ok_bl):
            regr_bl += 1

    # ---------------- PASS 2B: Single-Token Pairwise Visual Duel (Qwen3-VL-2B-Instruct) ----------------
    duel_id = "Qwen/Qwen3-VL-2B-Instruct"
    duel_dtype = rerank_dtype
    torch.cuda.reset_peak_memory_stats(device)
    t_load2 = time.time()
    d_proc = AutoProcessor.from_pretrained(duel_id)
    d_model = Qwen3VLForConditionalGeneration.from_pretrained(
        duel_id, torch_dtype=duel_dtype
    ).to(device).eval()
    tok_A = d_proc.tokenizer.encode("A", add_special_tokens=False)[0]
    tok_B = d_proc.tokenizer.encode("B", add_special_tokens=False)[0]
    print(f"[PASS2B] Loaded {duel_id} ({duel_dtype}) in {time.time()-t_load2:.1f}s (tok_A={tok_A}, tok_B={tok_B})", flush=True)

    def duel_once(q_text: str, path_a: str, path_b: str) -> tuple[float, float]:
        sbs = make_side_by_side(path_a, path_b, tile_size=336)
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": sbs, "min_pixels": 128 * 128, "max_pixels": 672 * 384},
                    {
                        "type": "text",
                        "text": (
                            f"Query description: {q_text}\n"
                            "Look closely at Image A (left) and Image B (right), paying special attention "
                            "to the person's exact action/anomaly and clothing/appearance. "
                            "Which image matches the query better? Reply with only a single letter: A or B."
                        ),
                    },
                ],
            }
        ]
        text = d_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(msgs, image_patch_size=16)
        inputs = d_proc(
            text=[text], images=images, videos=videos, padding=True, do_resize=False, return_tensors="pt"
        ).to(device)
        t0 = time.time()
        with torch.no_grad():
            logits = d_model(**inputs).logits[0, -1].float()
            delta = float((logits[tok_A] - logits[tok_B]).item())
        torch.cuda.synchronize(device)
        return delta, (time.time() - t0) * 1000.0

    # 1-sample FP16 overflow check for Pass 2B as well
    d_probe, _ = duel_once(exp3_cases[0]["caption"], exp3_cases[0]["cand_paths"][0], exp3_cases[0]["cand_paths"][1])
    if not np.isfinite(d_probe) and duel_dtype == torch.float16:
        print("[PASS2B WARN] FP16 overflow detected; reloading in bfloat16...", flush=True)
        del d_model
        gc.collect()
        torch.cuda.empty_cache()
        duel_dtype = torch.bfloat16
        torch.cuda.reset_peak_memory_stats(device)
        d_model = Qwen3VLForConditionalGeneration.from_pretrained(
            duel_id, torch_dtype=duel_dtype
        ).to(device).eval()

    # Run Pass 2B on the top-2 candidates from Pass 2A (and evaluate specifically on close ties + GT-in-top2!)
    duel_latencies = []
    duel_top2_has_gt = 0
    duel_wins_1pass = 0
    duel_wins_debiased = 0
    pass2a_top2_wins = 0

    # Also evaluate final pipeline R@1 when applying Pass 2B on top-2 ties (bottom 40% Pass 2A margin)
    p2a_margins = []
    p2a_orders = []
    for logits in pass2a_logits_all:
        ord_i = np.argsort(-np.array(logits))
        p2a_orders.append(ord_i)
        p2a_margins.append(float(logits[ord_i[0]] - logits[ord_i[1]]))
    tie_thr = float(np.percentile(p2a_margins, 40))

    final_r1_all_duel = 0
    final_r1_tie_duel = 0
    tie_count = 0

    for ci, (case, ord_i, m_2a) in enumerate(zip(exp3_cases, p2a_orders, p2a_margins)):
        c0, c1 = int(ord_i[0]), int(ord_i[1])
        gt_pos = case["cand_indices"].index(case["gt_gallery_idx"])
        d_ab, lat1 = duel_once(case["caption"], case["cand_paths"][c0], case["cand_paths"][c1])
        d_ba, lat2 = duel_once(case["caption"], case["cand_paths"][c1], case["cand_paths"][c0])
        duel_latencies.extend([lat1, lat2])
        d_deb = 0.5 * (d_ab - d_ba)

        winner_1p = c0 if d_ab >= 0 else c1
        winner_deb = c0 if d_deb >= 0 else c1

        if gt_pos in (c0, c1):
            duel_top2_has_gt += 1
            if c0 == gt_pos:
                pass2a_top2_wins += 1
            if winner_1p == gt_pos:
                duel_wins_1pass += 1
            if winner_deb == gt_pos:
                duel_wins_debiased += 1

        if winner_deb == gt_pos:
            final_r1_all_duel += 1

        if m_2a <= tie_thr:
            tie_count += 1
            if winner_deb == gt_pos:
                final_r1_tie_duel += 1
        else:
            if c0 == gt_pos:
                final_r1_tie_duel += 1

        if (ci + 1) % 25 == 0:
            print(f"[PASS2B] Dueled {ci+1}/{len(exp3_cases)} top-2 pairs ({np.mean(duel_latencies):.1f} ms/pass)", flush=True)

    peak_vram_2b = torch.cuda.max_memory_allocated(device) / 1e9
    del d_model, d_proc
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "n_routed_queries": len(exp3_cases),
        "n_stage1_missed_r1_in_routed": int(sum(missed_mask)),
        "n_stage1_hit_r1_in_routed": int(sum(hit_mask)),
        "stage1_baseline_on_routed": {
            "all": eval_ranking(s1_scores),
            "stage1_missed_slice": eval_ranking(s1_scores, missed_mask),
            "stage1_hit_slice": eval_ranking(s1_scores, hit_mask),
        },
        "pass2a_reranker_2b": {
            "model": reranker_id,
            "dtype": str(rerank_dtype),
            "peak_vram_gb": round(peak_vram_2a, 2),
            "mean_ms_per_pass": round(float(np.mean(pass2a_latencies)), 1),
            "projected_time_min_for_7000_passes_single_t4": round(
                float(np.mean(pass2a_latencies)) * 7000 / 60000.0, 1
            ),
            "nan_count": pass2a_nan_count,
            "reranker_only": {
                "all": eval_ranking(pass2a_logits_all),
                "stage1_missed_slice": eval_ranking(pass2a_logits_all, missed_mask),
                "stage1_hit_slice": eval_ranking(pass2a_logits_all, hit_mask),
                "fixes": fixes_2a,
                "regressions": regr_2a,
                "net_gain_queries": fixes_2a - regr_2a,
            },
            "stage1_plus_2a_blend": {
                "all": eval_ranking(blend_scores),
                "stage1_missed_slice": eval_ranking(blend_scores, missed_mask),
                "stage1_hit_slice": eval_ranking(blend_scores, hit_mask),
                "fixes": fixes_bl,
                "regressions": regr_bl,
                "net_gain_queries": fixes_bl - regr_bl,
            },
        },
        "pass2b_pairwise_visual_duel": {
            "model": duel_id,
            "dtype": str(rerank_dtype),
            "peak_vram_gb": round(peak_vram_2b, 2),
            "mean_ms_per_single_forward_pass": round(float(np.mean(duel_latencies)), 1),
            "top2_pairs_containing_gt": duel_top2_has_gt,
            "pass2a_acc_on_top2_with_gt": round(100.0 * pass2a_top2_wins / max(duel_top2_has_gt, 1), 2),
            "duel_1pass_acc_on_top2_with_gt": round(100.0 * duel_wins_1pass / max(duel_top2_has_gt, 1), 2),
            "duel_debiased_2pass_acc_on_top2_with_gt": round(
                100.0 * duel_wins_debiased / max(duel_top2_has_gt, 1), 2
            ),
            "final_r1_if_duel_all_top2": round(100.0 * final_r1_all_duel / len(exp3_cases), 2),
            "final_r1_if_duel_bottom40pct_ties_only": round(100.0 * final_r1_tie_duel / len(exp3_cases), 2),
            "tie_margin_threshold": round(tie_thr, 4),
            "ties_dueled": tie_count,
        },
    }
    print("[EXP3 SUMMARY]", json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    t_start = time.time()
    install_deps()
    sys_info = log_sys_info()

    siglip_id = "google/siglip2-so400m-patch14-384"
    from transformers import AutoTokenizer

    siglip_tok = AutoTokenizer.from_pretrained(siglip_id)

    full_report = {"sys_info": sys_info}
    full_report["exp1b_10shard_audit"] = run_exp1b_10shard_audit(siglip_tok)
    (OUT_DIR / "report.json").write_text(json.dumps(full_report, indent=2))

    exp2a_summary, exp3_cases = run_exp2a_labeled_audit(siglip_id, siglip_tok)
    full_report["exp2a_siglip2_labeled"] = exp2a_summary
    (OUT_DIR / "report.json").write_text(json.dumps(full_report, indent=2))

    full_report["exp2b_real_test_audit"] = run_exp2b_real_test_audit(siglip_id)
    (OUT_DIR / "report.json").write_text(json.dumps(full_report, indent=2))

    full_report["exp3_qwen3_2b_rerank_duel"] = run_exp3_reranker_and_duel(exp3_cases)
    full_report["total_runtime_min"] = round((time.time() - t_start) / 60.0, 2)
    (OUT_DIR / "report.json").write_text(json.dumps(full_report, indent=2))
    print(f"\n=== ALL EXPERIMENTS COMPLETE in {full_report['total_runtime_min']} min ===", flush=True)


if __name__ == "__main__":
    main()
