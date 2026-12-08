#!/usr/bin/env python3
"""
Offline Kaggle Dual-T4 Audit for ORTHO-CAS Proposal (ZERO internet required):
  Uses mounted Kaggle Dataset (pab-audit-shard0) + Kaggle Models:
    - llkh0a/siglip2-so400m-patch14-384/transformers/default
    - qwen-lm/qwen-3-vl/transformers/2b-instruct

Runs:
  - Exp 1B: 10-shard PAB metadata + exact SigLIP2 64-token truncation audit
  - Exp 2A: Zero-shot SigLIP2-SO400M-384 retrieval, counterfactual confusion,
            margin calibration & latency/VRAM audit on labeled imgs_0 (~13.6k images)
            + exports 100 hard routed queries (exp3_routed_cases.json) for local Qwen3-VL-Reranker-2B
  - Exp 2B: Real PAB2026 test-set (36.7k gallery + 1,978 queries) margin, collision & latency audit
  - Exp 3B: Qwen3-VL-2B-Instruct on T4 (Pointwise Yes/No + Pass 2B Single-Token Pairwise Visual Duel
            + exact T4 VRAM & ms/pass latency for 1-image Pass-2A and 2-image Pass-2B)
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

OUT_DIR = Path("/kaggle/working/results")
TMP_DATA = Path("/tmp/aicity_offline")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DATA.mkdir(parents=True, exist_ok=True)


def find_input_dir(patterns: list[str], required_file: str | None = None) -> Path:
    root = Path("/kaggle/input")
    candidates = []
    for p in root.rglob("*"):
        if not p.is_dir():
            continue
        low = str(p).lower()
        if all(pat in low for pat in patterns):
            if required_file is None or (p / required_file).exists():
                candidates.append(p)
    if required_file is not None and not candidates:
        for f in root.rglob(required_file):
            if all(pat in str(f.parent).lower() for pat in patterns):
                candidates.append(f.parent)
    if not candidates:
        # Print directory listing for debugging
        top = [str(x) for x in root.glob("*/*")] if root.exists() else []
        raise FileNotFoundError(
            f"Could not find input matching {patterns} (file={required_file}). Available: {top[:20]}"
        )
    candidates.sort(key=lambda x: len(str(x)))
    return candidates[0]


def log_sys_info() -> dict:
    import torch
    import transformers

    info = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "gpus": [],
        "disk_tmp_free_gb": round(shutil.disk_usage("/tmp").free / 1e9, 2),
        "disk_working_free_gb": round(shutil.disk_usage("/kaggle/working").free / 1e9, 2),
    }
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        info["gpus"].append({"id": i, "name": p.name, "vram_gb": round(p.total_memory / 1e9, 2)})
    print("[SYS]", json.dumps(info, indent=2), flush=True)
    return info


def norm_str(s: str | None) -> str:
    return " ".join((s or "").strip().lower().split())


def run_exp1b_10shard_audit(data_dir: Path, siglip_tokenizer) -> dict:
    import numpy as np

    print("\n=== EXP 1B: 10-Shard Metadata + Exact SigLIP2 Tokenizer Audit ===", flush=True)
    action_counter: Counter = Counter()
    normal_counter: Counter = Counter()
    anomaly_counter: Counter = Counter()
    scene_counter: Counter = Counter()
    subdir_counter: Counter = Counter()
    slot_set: set[str] = set()
    action_scene_strata: set[tuple[str, str]] = set()
    saturation = []

    train_tok_lens: list[int] = []
    train_word_lens: list[int] = []
    total_rows = 0
    gf_pairs_total = 0
    gf_same_scene = 0
    gf_diff_action = 0

    for si in range(10):
        fp = data_dir / f"imgs_{si}.json"
        if not fp.exists():
            print(f"[EXP1B WARN] Missing {fp}, stopping at {si} shards", flush=True)
            break
        rows = [json.loads(l) for l in fp.open() if l.strip()]
        total_rows += len(rows)
        by_sub_idx: dict[tuple[str, str], dict] = {}
        caps_batch = []

        for r in rows:
            img = r["image"]
            parts = img.split("/")
            subdir = parts[-2] if len(parts) >= 2 else "unknown"
            stem = Path(parts[-1]).stem
            subdir_counter[subdir] += 1
            slot_set.add(f"{subdir}/{stem}")
            by_sub_idx[(subdir, stem)] = r

            sc = norm_str(r.get("scene"))
            scene_counter[sc] += 1
            if "anomaly" in r and r["anomaly"]:
                act = norm_str(r["anomaly"])
                anomaly_counter[act] += 1
            else:
                act = norm_str(r.get("normal"))
                normal_counter[act] += 1
            action_counter[act] += 1
            action_scene_strata.add((act, sc))

            cap = r.get("caption", "")
            caps_batch.append(cap)
            train_word_lens.append(len(cap.split()))

        enc = siglip_tokenizer(caps_batch, add_special_tokens=True, truncation=False)
        train_tok_lens.extend(len(ids) for ids in enc["input_ids"])

        goal_ids = {idx for (sub, idx) in by_sub_idx if sub == "goal"}
        full_ids = {idx for (sub, idx) in by_sub_idx if sub == "full"}
        for idx in goal_ids & full_ids:
            gf_pairs_total += 1
            rg = by_sub_idx[("goal", idx)]
            rf = by_sub_idx[("full", idx)]
            if norm_str(rg.get("scene")) == norm_str(rf.get("scene")):
                gf_same_scene += 1
            ag = norm_str(rg.get("normal") or rg.get("anomaly"))
            af = norm_str(rf.get("anomaly") or rf.get("normal"))
            if ag != af:
                gf_diff_action += 1

        saturation.append(
            {
                "num_shards": si + 1,
                "cum_rows": total_rows,
                "unique_prompt_slots": len(slot_set),
                "unique_actions": len(action_counter),
                "unique_scenes": len(scene_counter),
                "unique_action_scene_strata": len(action_scene_strata),
            }
        )

    test_queries = [json.loads(l) for l in (data_dir / "query_text.json").open() if l.strip()]
    test_caps = [q["caption"] for q in test_queries]
    test_enc = siglip_tokenizer(test_caps, add_special_tokens=True, truncation=False)
    test_tok_lens = [len(ids) for ids in test_enc["input_ids"]]
    test_word_lens = [len(c.split()) for c in test_caps]

    tr_t = np.array(train_tok_lens)
    te_t = np.array(test_tok_lens)
    n_shards = len(saturation)

    res = {
        "shards_audited": n_shards,
        "total_rows": total_rows,
        "avg_rows_per_shard": round(total_rows / max(n_shards, 1), 1),
        "projected_total_75_shards": round(total_rows / max(n_shards, 1) * 75),
        "subdir_counts": dict(subdir_counter),
        "unique_prompt_slots_10shards": len(slot_set),
        "mean_gens_per_slot_10shards": round(total_rows / max(len(slot_set), 1), 2),
        "projected_gens_per_slot_75shards": round((total_rows / max(len(slot_set), 1)) * (75.0 / max(n_shards, 1)), 1),
        "unique_actions_10shards": len(action_counter),
        "unique_scenes_10shards": len(scene_counter),
        "unique_action_scene_strata_10shards": len(action_scene_strata),
        "top_10_anomaly_actions": anomaly_counter.most_common(10),
        "top_10_normal_actions": normal_counter.most_common(10),
        "falling_share_of_all_pct": round(100.0 * anomaly_counter.get("falling", 0) / max(total_rows, 1), 2),
        "falling_share_of_anomaly_pct": round(
            100.0 * anomaly_counter.get("falling", 0) / max(sum(anomaly_counter.values()), 1), 2
        ),
        "goal_full_shared_idx_pairs": gf_pairs_total,
        "goal_full_same_scene_pct": round(100.0 * gf_same_scene / max(gf_pairs_total, 1), 2),
        "goal_full_diff_action_pct": round(100.0 * gf_diff_action / max(gf_pairs_total, 1), 2),
        "saturation_curve": saturation,
        "exact_siglip2_tokenization": {
            "model_max_length": getattr(siglip_tokenizer, "model_max_length", 64),
            "train_tok_mean": round(float(tr_t.mean()), 2),
            "train_tok_median": round(float(np.median(tr_t)), 1),
            "train_tok_p90": round(float(np.percentile(tr_t, 90)), 1),
            "train_tok_max": int(tr_t.max()),
            "train_pct_gt_64": round(100.0 * float((tr_t > 64).mean()), 2),
            "train_pct_gt_77": round(100.0 * float((tr_t > 77).mean()), 2),
            "test_queries": len(test_caps),
            "test_tok_mean": round(float(te_t.mean()), 2),
            "test_tok_median": round(float(np.median(te_t)), 1),
            "test_tok_p90": round(float(np.percentile(te_t, 90)), 1),
            "test_tok_max": int(te_t.max()),
            "test_pct_gt_64": round(100.0 * float((te_t > 64).mean()), 2),
            "test_pct_gt_77": round(100.0 * float((te_t > 77).mean()), 2),
            "train_word_mean": round(float(np.mean(train_word_lens)), 2),
            "test_word_mean": round(float(np.mean(test_word_lens)), 2),
        },
    }
    print("[EXP1B SUMMARY]", json.dumps(res["exact_siglip2_tokenization"], indent=2), flush=True)
    return res


def extract_and_index_zip(zip_path: Path, dst_dir: Path) -> dict[str, Path]:
    if not dst_dir.exists() or not any(dst_dir.iterdir()):
        dst_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dst_dir)
        print(f"[UNZIP] {zip_path.name} -> {dst_dir} in {time.time()-t0:.1f}s", flush=True)

    lookup: dict[str, Path] = {}
    img_exts = {".jpg", ".jpeg", ".png", ".webp"}
    count = 0
    for p in dst_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in img_exts:
            count += 1
            rel = p.relative_to(dst_dir)
            parts = rel.parts
            if len(parts) >= 2:
                key2 = f"{parts[-2]}/{p.stem}"
                lookup[key2] = p
            lookup[p.stem] = p
    print(f"[INDEX] Found {count} images under {dst_dir}", flush=True)
    return lookup


def resolve_row_image(img_field: str, lookup: dict[str, Path]) -> Path | None:
    parts = img_field.replace("\\", "/").split("/")
    stem = Path(parts[-1]).stem
    if len(parts) >= 2:
        k2 = f"{parts[-2]}/{stem}"
        if k2 in lookup:
            return lookup[k2]
    return lookup.get(stem)


def encode_images_dual_gpu(
    model_path: str, image_paths: list[Path], batch_size: int = 64
) -> tuple["np.ndarray", float, float]:
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoImageProcessor, AutoModel

    n_gpus = max(1, torch.cuda.device_count())
    img_proc = AutoImageProcessor.from_pretrained(model_path)

    class ImgDS(Dataset):
        def __init__(self, paths):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            return Image.open(self.paths[idx]).convert("RGB")

    def worker(gpu_id: int, subset_paths: list[Path]):
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        model = AutoModel.from_pretrained(model_path, dtype=torch.float16).to(device).eval()

        def collate(imgs):
            return img_proc(images=imgs, return_tensors="pt")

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

    t0 = time.time()
    if n_gpus >= 2 and len(image_paths) >= 200:
        mid = len(image_paths) // 2
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(worker, 0, image_paths[:mid])
            f1 = ex.submit(worker, 1, image_paths[mid:])
            e0, v0 = f0.result()
            e1, v1 = f1.result()
        all_embs = np.concatenate([e0, e1], axis=0)
        peak_gb = max(v0, v1)
    else:
        all_embs, peak_gb = worker(0, image_paths)
    elapsed = time.time() - t0
    print(
        f"[ENCODE IMG] {len(image_paths)} imgs on {n_gpus} GPU(s) in {elapsed:.1f}s "
        f"({len(image_paths)/elapsed:.1f} img/s), peak VRAM={peak_gb:.2f} GB/GPU",
        flush=True,
    )
    return all_embs, elapsed, peak_gb


def encode_texts_siglip(model_path: str, texts: list[str], batch_size: int = 128) -> "np.ndarray":
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path, dtype=torch.float16).to(device).eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tok(
                texts[i : i + batch_size],
                padding="max_length",
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(device)
            feat = model.get_text_features(**batch)
            if hasattr(feat, "pooler_output"):
                feat = feat.pooler_output
            feat = torch.nn.functional.normalize(feat.float(), dim=-1)
            embs.append(feat.cpu().numpy().astype(np.float16))
    del model
    torch.cuda.empty_cache()
    return np.concatenate(embs, axis=0)


def run_exp2a_labeled_audit(data_dir: Path, model_path: str, siglip_tokenizer) -> tuple[dict, list[dict]]:
    import numpy as np
    import torch

    print("\n=== EXP 2A: Zero-Shot SigLIP2-SO400M-384 on Labeled imgs_0 Shard ===", flush=True)
    zip_path = data_dir / "imgs_0.zip.bin"
    if not zip_path.exists():
        zip_path = data_dir / "imgs_0.zip"
    img_dir = TMP_DATA / "imgs_0_extracted"
    lookup = extract_and_index_zip(zip_path, img_dir)
    if str(zip_path).startswith(str(TMP_DATA)):
        zip_path.unlink(missing_ok=True)

    raw_rows = [json.loads(l) for l in (data_dir / "imgs_0.json").open() if l.strip()]
    seen_paths = set()
    rows = []
    paths = []
    for r in raw_rows:
        p = resolve_row_image(r["image"], lookup)
        if p is not None and p not in seen_paths:
            seen_paths.add(p)
            rows.append(r)
            paths.append(p)
    print(f"[EXP2A] Matched {len(rows)} / {len(raw_rows)} rows to image files", flush=True)

    img_embs, enc_img_s, peak_vram_gb = encode_images_dual_gpu(model_path, paths, batch_size=64)

    # Select 2,000 stratified queries (1,000 normal + 1,000 anomaly)
    rng = np.random.default_rng(42)
    norm_idx = [i for i, r in enumerate(rows) if not r.get("anomaly")]
    anom_idx = [i for i, r in enumerate(rows) if r.get("anomaly")]
    q_norm = rng.choice(norm_idx, size=min(1000, len(norm_idx)), replace=False).tolist()
    q_anom = rng.choice(anom_idx, size=min(1000, len(anom_idx)), replace=False).tolist()
    q_indices = q_norm + q_anom
    q_captions = [rows[i]["caption"] for i in q_indices]
    q_tok_lens = [len(ids) for ids in siglip_tokenizer(q_captions, add_special_tokens=True, truncation=False)["input_ids"]]

    t_txt = time.time()
    txt_embs = encode_texts_siglip(model_path, q_captions, batch_size=128)
    enc_txt_s = time.time() - t_txt

    t_search = time.time()
    G_t = torch.from_numpy(img_embs.astype(np.float32)).cuda()
    Q_t = torch.from_numpy(txt_embs.astype(np.float32)).cuda()
    sims = (Q_t @ G_t.T).cpu().numpy()
    search_ms = (time.time() - t_search) * 1000.0
    del G_t, Q_t
    torch.cuda.empty_cache()

    n_q = len(q_indices)
    ranks = np.empty(n_q, dtype=np.int32)
    margins = np.empty(n_q, dtype=np.float32)
    top1_ids = np.empty(n_q, dtype=np.int32)
    top12_ids = np.empty((n_q, 12), dtype=np.int32)
    top12_scores = np.empty((n_q, 12), dtype=np.float32)

    for qi, gt_idx in enumerate(q_indices):
        row_s = sims[qi]
        gt_score = row_s[gt_idx]
        ranks[qi] = int((row_s > gt_score).sum()) + 1
        part = np.argpartition(-row_s, 12)[:12]
        order = part[np.argsort(-row_s[part])]
        top12_ids[qi] = order
        top12_scores[qi] = row_s[order]
        top1_ids[qi] = order[0]
        margins[qi] = float(row_s[order[0]] - row_s[order[1]])

    def calc_metrics(r_arr: np.ndarray) -> dict:
        return {
            "n": int(len(r_arr)),
            "R@1": round(100.0 * float((r_arr == 1).mean()), 2),
            "R@5": round(100.0 * float((r_arr <= 5).mean()), 2),
            "R@10": round(100.0 * float((r_arr <= 10).mean()), 2),
            "R@12": round(100.0 * float((r_arr <= 12).mean()), 2),
            "R@50": round(100.0 * float((r_arr <= 50).mean()), 2),
            "mAP_MRR": round(100.0 * float((1.0 / r_arr).mean()), 2),
        }

    is_anom = np.array([bool(rows[i].get("anomaly")) for i in q_indices])
    is_trunc = np.array([l > 64 for l in q_tok_lens])

    # Failure taxonomy on R@1 misses
    fail_total = 0
    fail_same_scene = 0
    fail_same_action = 0
    fail_diff_action = 0
    fail_normal_anomaly_flip = 0
    fail_same_scene_diff_action = 0
    fail_high_vis_sim_diff_action = 0

    for qi, gt_idx in enumerate(q_indices):
        if ranks[qi] == 1:
            continue
        fail_total += 1
        pred_idx = int(top1_ids[qi])
        rg, rp = rows[gt_idx], rows[pred_idx]
        sg, sp = norm_str(rg.get("scene")), norm_str(rp.get("scene"))
        ag = norm_str(rg.get("anomaly") or rg.get("normal"))
        ap = norm_str(rp.get("anomaly") or rp.get("normal"))
        an_g, an_p = bool(rg.get("anomaly")), bool(rp.get("anomaly"))

        if sg == sp and sg != "":
            fail_same_scene += 1
        if ag == ap:
            fail_same_action += 1
        else:
            fail_diff_action += 1
            if sg == sp and sg != "":
                fail_same_scene_diff_action += 1
            vis_sim = float(np.dot(img_embs[gt_idx].astype(np.float32), img_embs[pred_idx].astype(np.float32)))
            if vis_sim >= 0.70:
                fail_high_vis_sim_diff_action += 1
        if an_g != an_p:
            fail_normal_anomaly_flip += 1

    # Margin-vs-Accuracy calibration
    m_order = np.argsort(margins)
    margin_buckets = []
    for lo, hi in [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]:
        i0, i1 = int(n_q * lo / 100), int(n_q * hi / 100)
        sl = m_order[i0:i1]
        margin_buckets.append(
            {
                "percentile_band": f"p{lo}-p{hi}",
                "margin_min": round(float(margins[sl].min()), 5),
                "margin_max": round(float(margins[sl].max()), 5),
                "R@1": round(100.0 * float((ranks[sl] == 1).mean()), 2),
                "R@12": round(100.0 * float((ranks[sl] <= 12).mean()), 2),
                "miss_rate_R1_pct": round(100.0 * float((ranks[sl] > 1).mean()), 2),
                "recoverable_in_top12_pct": round(100.0 * float(((ranks[sl] > 1) & (ranks[sl] <= 12)).mean()), 2),
            }
        )

    routing_capture = {}
    total_misses = int((ranks > 1).sum())
    total_recov12 = int(((ranks > 1) & (ranks <= 12)).sum())
    for pct in [20, 30, 35, 40, 50]:
        k = int(n_q * pct / 100)
        routed = m_order[:k]
        misses_in = int((ranks[routed] > 1).sum())
        recov_in = int(((ranks[routed] > 1) & (ranks[routed] <= 12)).sum())
        routing_capture[f"bottom_{pct}pct"] = {
            "margin_threshold": round(float(margins[routed[-1]]), 5),
            "routed_queries": k,
            "captures_pct_of_all_R1_errors": round(100.0 * misses_in / max(total_misses, 1), 2),
            "captures_pct_of_recoverable_top12_errors": round(100.0 * recov_in / max(total_recov12, 1), 2),
            "R@1_inside_routed": round(100.0 * float((ranks[routed] == 1).mean()), 2),
            "R@1_outside_routed": round(100.0 * float((ranks[m_order[k:]] == 1).mean()), 2),
        }

    # Embedding-mined visual counterfactuals
    print("[EXP2A] Mining visual counterfactuals via frozen SigLIP2 image-image similarity...", flush=True)
    G_f = torch.from_numpy(img_embs.astype(np.float32)).cuda()
    cf_pairs = 0
    cf_sims = []
    cf_same_scene = 0
    for start in range(0, len(rows), 1024):
        end = min(start + 1024, len(rows))
        sub = (G_f[start:end] @ G_f.T).cpu().numpy()
        for bi in range(end - start):
            gi = start + bi
            sub[bi, gi] = -1.0
            top5 = np.argpartition(-sub[bi], 5)[:5]
            top5 = top5[np.argsort(-sub[bi, top5])]
            ag = norm_str(rows[gi].get("anomaly") or rows[gi].get("normal"))
            sg = norm_str(rows[gi].get("scene"))
            for cand in top5:
                ac = norm_str(rows[cand].get("anomaly") or rows[cand].get("normal"))
                if ac != ag:
                    s_val = float(sub[bi, cand])
                    cf_sims.append(s_val)
                    if s_val >= 0.75:
                        cf_pairs += 1
                    if norm_str(rows[cand].get("scene")) == sg:
                        cf_same_scene += 1
                    break
    del G_f
    torch.cuda.empty_cache()

    # Build 100 hard routed queries for Exp 3 (bottom-margin band where GT is in Top-12)
    routed_pool = [int(idx) for idx in m_order[: int(n_q * 0.40)] if ranks[idx] <= 12]
    missed_pool = [idx for idx in routed_pool if ranks[idx] > 1]
    hit_pool = [idx for idx in routed_pool if ranks[idx] == 1]
    selected_qi = missed_pool[:70] + hit_pool[:30]
    if len(selected_qi) < 100:
        extra = [idx for idx in routed_pool if idx not in set(selected_qi)]
        selected_qi.extend(extra[: 100 - len(selected_qi)])
    selected_qi = selected_qi[:100]

    exp3_cases = []
    for qi in selected_qi:
        gt_idx = q_indices[qi]
        cands = top12_ids[qi].tolist()
        if gt_idx not in cands:
            continue
        exp3_cases.append(
            {
                "query_idx": qi,
                "gt_gallery_idx": gt_idx,
                "gt_image_rel": rows[gt_idx]["image"],
                "caption": rows[gt_idx]["caption"],
                "gt_action": rows[gt_idx].get("anomaly") or rows[gt_idx].get("normal"),
                "gt_is_anomaly": bool(rows[gt_idx].get("anomaly")),
                "gt_rank_stage1": int(ranks[qi]),
                "stage1_margin": float(margins[qi]),
                "cand_indices": cands,
                "cand_image_rels": [rows[c]["image"] for c in cands],
                "cand_scores_stage1": [float(s) for s in top12_scores[qi].tolist()],
                "cand_paths": [str(paths[c]) for c in cands],
                "cand_actions": [rows[c].get("anomaly") or rows[c].get("normal") for c in cands],
            }
        )

    # Save portable exp3_routed_cases.json (without /tmp paths) for local Qwen3-VL-Reranker-2B
    portable_cases = [{k: v for k, v in c.items() if k != "cand_paths"} for c in exp3_cases]
    (OUT_DIR / "exp3_routed_cases.json").write_text(json.dumps(portable_cases, indent=2))

    summary = {
        "model": "google/siglip2-so400m-patch14-384 (Kaggle mirror)",
        "gallery_size": len(rows),
        "query_size": n_q,
        "encode_gallery_time_s": round(enc_img_s, 1),
        "gallery_throughput_img_per_s": round(len(rows) / enc_img_s, 1),
        "encode_queries_time_s": round(enc_txt_s, 2),
        "gpu_matmul_search_ms": round(search_ms, 1),
        "peak_vram_gb_per_t4": round(peak_vram_gb, 2),
        "projected_36773_gallery_encode_min_dual_t4": round((36773.0 / (len(rows) / enc_img_s)) / 60.0, 2),
        "overall": calc_metrics(ranks),
        "normal_queries": calc_metrics(ranks[~is_anom]),
        "anomaly_queries": calc_metrics(ranks[is_anom]),
        "short_le64_tok_queries": calc_metrics(ranks[~is_trunc]),
        "truncated_gt64_tok_queries": calc_metrics(ranks[is_trunc]),
        "failure_taxonomy_on_R1_misses": {
            "total_R1_misses": fail_total,
            "recoverable_in_top12": total_recov12,
            "recoverable_pct_of_misses": round(100.0 * total_recov12 / max(fail_total, 1), 2),
            "top1_wrong_action_pct": round(100.0 * fail_diff_action / max(fail_total, 1), 2),
            "top1_same_action_diff_person_pct": round(100.0 * fail_same_action / max(fail_total, 1), 2),
            "top1_normal_anomaly_flip_pct": round(100.0 * fail_normal_anomaly_flip / max(fail_total, 1), 2),
            "top1_same_scene_pct": round(100.0 * fail_same_scene / max(fail_total, 1), 2),
            "top1_same_scene_diff_action_pct": round(100.0 * fail_same_scene_diff_action / max(fail_total, 1), 2),
            "top1_high_vis_sim_ge070_diff_action_pct": round(
                100.0 * fail_high_vis_sim_diff_action / max(fail_total, 1), 2
            ),
        },
        "margin_calibration_buckets": margin_buckets,
        "uncertainty_routing_capture": routing_capture,
        "embedding_mined_counterfactuals_imgs0": {
            "images_with_diff_action_nn_vis_sim_ge075": cf_pairs,
            "pct_with_diff_action_nn_vis_sim_ge075": round(100.0 * cf_pairs / max(len(rows), 1), 2),
            "mean_diff_action_nn_vis_sim": round(float(np.mean(cf_sims)), 4),
            "p90_diff_action_nn_vis_sim": round(float(np.percentile(cf_sims, 90)), 4),
            "same_scene_pct_among_mined_nn": round(100.0 * cf_same_scene / max(len(cf_sims), 1), 2),
        },
    }
    print("[EXP2A SUMMARY]", json.dumps(summary, indent=2), flush=True)
    return summary, exp3_cases


def run_exp2b_real_test_audit(data_dir: Path, model_path: str) -> dict:
    import numpy as np
    import torch

    print("\n=== EXP 2B: Real PAB2026 Test-Set Margin & Collision Audit ===", flush=True)
    gal_zip = data_dir / "gallery.zip.bin"
    if not gal_zip.exists():
        gal_zip = data_dir / "gallery.zip"
    if not gal_zip.exists():
        return {"skipped": True, "reason": "gallery.zip not in dataset"}
    try:
        gal_dir = TMP_DATA / "real_gallery"
        gal_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with zipfile.ZipFile(gal_zip, "r") as zf:
            zf.extractall(gal_dir)
        if str(gal_zip).startswith(str(TMP_DATA)):
            gal_zip.unlink(missing_ok=True)
        print(f"[EXP2B] Unzipped gallery.zip in {time.time()-t0:.1f}s", flush=True)

        img_exts = {".jpg", ".jpeg", ".png", ".webp"}
        gal_paths = sorted(p for p in gal_dir.rglob("*") if p.is_file() and p.suffix.lower() in img_exts)
        print(f"[EXP2B] Real gallery count: {len(gal_paths)}", flush=True)

        test_queries = [json.loads(l) for l in (data_dir / "query_text.json").open() if l.strip()]
        q_caps = [q["caption"] for q in test_queries]

        img_embs, enc_s, peak_vram_gb = encode_images_dual_gpu(model_path, gal_paths, batch_size=64)
        txt_embs = encode_texts_siglip(model_path, q_caps, batch_size=128)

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

        shutil.rmtree(gal_dir, ignore_errors=True)
        del G_t, Q_t, sims, img_embs, txt_embs
        gc.collect()
        torch.cuda.empty_cache()
        return res
    except Exception as e:
        print(f"[EXP2B WARN] Skipped due to error: {e}", flush=True)
        return {"skipped": True, "reason": str(e)}


def resize_for_qwen3(im, max_side: int = 384):
    """Resize PIL image preserving aspect ratio, rounding dimensions to multiples of 32."""
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    nw = max(64, int(round(w * scale / 32.0)) * 32)
    nh = max(64, int(round(h * scale / 32.0)) * 32)
    return im.resize((nw, nh))


def make_side_by_side(path_a: str, path_b: str, tile_size: int = 320):
    from PIL import Image, ImageDraw

    def prep(p: str, label: str):
        im = Image.open(p).convert("RGB")
        im.thumbnail((tile_size, tile_size))
        canvas = Image.new("RGB", (tile_size, tile_size), (16, 16, 16))
        ox = (tile_size - im.width) // 2
        oy = (tile_size - im.height) // 2
        canvas.paste(im, (ox, oy))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([4, 4, 96, 26], fill=(0, 0, 0))
        draw.text((10, 9), label, fill=(255, 255, 0))
        return canvas

    a = prep(path_a, "Image A")
    b = prep(path_b, "Image B")
    out = Image.new("RGB", (tile_size * 2, tile_size), (0, 0, 0))
    out.paste(a, (0, 0))
    out.paste(b, (tile_size, 0))
    return out


def run_exp3_qwen3_2b_t4(qwen_path: str, exp3_cases: list[dict]) -> dict:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    print(f"\n=== EXP 3 (T4): Qwen3-VL-2B-Instruct Pointwise + Pairwise Visual Duel on {len(exp3_cases)} Hard Queries ===", flush=True)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    t_load = time.time()

    proc = AutoProcessor.from_pretrained(qwen_path)
    tok_yes = proc.tokenizer.encode("yes", add_special_tokens=False)[0]
    tok_no = proc.tokenizer.encode("no", add_special_tokens=False)[0]
    tok_A = proc.tokenizer.encode("A", add_special_tokens=False)[0]
    tok_B = proc.tokenizer.encode("B", add_special_tokens=False)[0]

    dtype = torch.float16
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        qwen_path, dtype=dtype
    ).to(device).eval()

    def build_pointwise_inputs(q_text: str, img_path: str):
        im = resize_for_qwen3(Image.open(img_path).convert("RGB"), max_side=384)
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im},
                    {
                        "type": "text",
                        "text": (
                            f"Query: {q_text}\n"
                            "Does this image accurately match the query's person appearance, scene, "
                            "and exact normal or anomalous action? Answer with a single word: yes or no."
                        ),
                    },
                ],
            }
        ]
        return proc.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(device)

    def build_duel_inputs(q_text: str, path_a: str, path_b: str):
        sbs = make_side_by_side(path_a, path_b, tile_size=320)
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": sbs},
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
        return proc.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(device)

    # 1-sample FP16 NaN probe on T4 -> automatic fallback to bfloat16
    probe_in = build_pointwise_inputs(exp3_cases[0]["caption"], exp3_cases[0]["cand_paths"][0])
    with torch.no_grad():
        p_logits = model(**probe_in).logits[0, -1].float()
        probe_val = float((p_logits[tok_yes] - p_logits[tok_no]).item())
    del probe_in, p_logits
    if not np.isfinite(probe_val):
        print("[EXP3-T4] FP16 overflow on T4; reloading in bfloat16...", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        dtype = torch.bfloat16
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            qwen_path, dtype=dtype
        ).to(device).eval()
        probe_in = build_pointwise_inputs(exp3_cases[0]["caption"], exp3_cases[0]["cand_paths"][0])
        with torch.no_grad():
            p_logits = model(**probe_in).logits[0, -1].float()
            probe_val = float((p_logits[tok_yes] - p_logits[tok_no]).item())
        del probe_in, p_logits
    print(f"[EXP3-T4] Loaded Qwen3-VL-2B-Instruct ({dtype}) in {time.time()-t_load:.1f}s (probe={probe_val:.3f})", flush=True)

    # Pass 2A-Instruct: zero-shot pointwise yes/no logit on all 12 candidates for 100 routed queries
    pw_logits_all = []
    pw_latencies = []
    pw_nan_count = 0
    for ci, case in enumerate(exp3_cases):
        q_logits = []
        for img_path in case["cand_paths"]:
            inp = build_pointwise_inputs(case["caption"], img_path)
            t0 = time.time()
            with torch.no_grad():
                lg = model(**inp).logits[0, -1].float()
                val = float((lg[tok_yes] - lg[tok_no]).item())
            torch.cuda.synchronize(device)
            pw_latencies.append((time.time() - t0) * 1000.0)
            if not np.isfinite(val):
                pw_nan_count += 1
                val = 0.0
            q_logits.append(val)
        pw_logits_all.append(q_logits)
        if (ci + 1) % 25 == 0:
            print(f"[EXP3-T4 Pointwise] {ci+1}/{len(exp3_cases)} queries ({np.mean(pw_latencies):.1f} ms/pass)", flush=True)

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
        return {"n": n, "R@1": round(100.0 * r1 / max(n, 1), 2), "mAP_within_top12": round(100.0 * mrr / max(n, 1), 2)}

    s1_scores = [c["cand_scores_stage1"] for c in exp3_cases]
    missed_mask = [c["gt_rank_stage1"] > 1 for c in exp3_cases]
    hit_mask = [c["gt_rank_stage1"] == 1 for c in exp3_cases]

    blend_scores = []
    for s1, s2 in zip(s1_scores, pw_logits_all):
        a1 = (np.array(s1) - np.mean(s1)) / (np.std(s1) + 1e-6)
        a2 = (np.array(s2) - np.mean(s2)) / (np.std(s2) + 1e-6)
        blend_scores.append((0.40 * a1 + 0.60 * a2).tolist())

    # Pass 2B: Single-token Pairwise Visual Duel on top-2 from Stage-1 AND top-2 from Blend
    def duel_once(q_text: str, path_a: str, path_b: str) -> tuple[float, float]:
        inp = build_duel_inputs(q_text, path_a, path_b)
        t0 = time.time()
        with torch.no_grad():
            lg = model(**inp).logits[0, -1].float()
            delta = float((lg[tok_A] - lg[tok_B]).item())
        torch.cuda.synchronize(device)
        return delta, (time.time() - t0) * 1000.0

    duel_latencies = []
    duel_nan_count = 0

    def run_duel_suite(base_scores: list[list[float]], tag: str) -> dict:
        nonlocal duel_nan_count
        top2_has_gt = 0
        base_wins = 0
        duel_1p_wins = 0
        duel_deb_wins = 0
        final_r1_all = 0
        final_r1_ties = 0
        margins_b = []
        orders_b = []
        for sc in base_scores:
            o = np.argsort(-np.array(sc))
            orders_b.append(o)
            margins_b.append(float(sc[o[0]] - sc[o[1]]))
        tie_thr = float(np.percentile(margins_b, 40))

        for ci, (case, ord_i, mb) in enumerate(zip(exp3_cases, orders_b, margins_b)):
            c0, c1 = int(ord_i[0]), int(ord_i[1])
            gt_pos = case["cand_indices"].index(case["gt_gallery_idx"])
            d_ab, l1 = duel_once(case["caption"], case["cand_paths"][c0], case["cand_paths"][c1])
            d_ba, l2 = duel_once(case["caption"], case["cand_paths"][c1], case["cand_paths"][c0])
            if not np.isfinite(d_ab):
                duel_nan_count += 1
                d_ab = 0.0
            if not np.isfinite(d_ba):
                duel_nan_count += 1
                d_ba = 0.0
            duel_latencies.extend([l1, l2])
            d_deb = 0.5 * (d_ab - d_ba)
            w_1p = c0 if d_ab >= 0 else c1
            w_deb = c0 if d_deb >= 0 else c1

            if gt_pos in (c0, c1):
                top2_has_gt += 1
                base_wins += int(c0 == gt_pos)
                duel_1p_wins += int(w_1p == gt_pos)
                duel_deb_wins += int(w_deb == gt_pos)
            final_r1_all += int(w_deb == gt_pos)
            final_r1_ties += int((w_deb if mb <= tie_thr else c0) == gt_pos)
        print(f"[EXP3-T4 Duel-{tag}] Done {len(exp3_cases)} pairs ({np.mean(duel_latencies):.1f} ms/pass)", flush=True)
        return {
            "top2_pairs_containing_gt": top2_has_gt,
            "base_acc_on_top2_with_gt": round(100.0 * base_wins / max(top2_has_gt, 1), 2),
            "duel_1pass_acc_on_top2_with_gt": round(100.0 * duel_1p_wins / max(top2_has_gt, 1), 2),
            "duel_debiased_2pass_acc_on_top2_with_gt": round(100.0 * duel_deb_wins / max(top2_has_gt, 1), 2),
            "final_r1_if_duel_all_top2": round(100.0 * final_r1_all / len(exp3_cases), 2),
            "final_r1_if_duel_bottom40pct_ties": round(100.0 * final_r1_ties / len(exp3_cases), 2),
        }

    duel_on_s1 = run_duel_suite(s1_scores, "Stage1Top2")
    duel_on_blend = run_duel_suite(blend_scores, "BlendTop2")

    peak_vram_gb = torch.cuda.max_memory_allocated(device) / 1e9
    del model, proc
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "model": "Qwen3-VL-2B-Instruct (Kaggle mirror)",
        "dtype": str(dtype),
        "peak_vram_gb_single_t4": round(peak_vram_gb, 2),
        "n_routed_queries": len(exp3_cases),
        "stage1_baseline_on_routed": {
            "all": eval_ranking(s1_scores),
            "stage1_missed_slice": eval_ranking(s1_scores, missed_mask),
            "stage1_hit_slice": eval_ranking(s1_scores, hit_mask),
        },
        "pointwise_instruct_2b": {
            "mean_ms_per_pass_t4": round(float(np.mean(pw_latencies)), 1),
            "projected_time_min_7000_passes_single_t4": round(float(np.mean(pw_latencies)) * 7000 / 60000.0, 1),
            "projected_time_min_7000_passes_dual_t4": round(float(np.mean(pw_latencies)) * 7000 / 120000.0, 1),
            "nan_count": pw_nan_count,
            "pointwise_only": {
                "all": eval_ranking(pw_logits_all),
                "stage1_missed_slice": eval_ranking(pw_logits_all, missed_mask),
                "stage1_hit_slice": eval_ranking(pw_logits_all, hit_mask),
            },
            "stage1_plus_pointwise_blend": {
                "all": eval_ranking(blend_scores),
                "stage1_missed_slice": eval_ranking(blend_scores, missed_mask),
                "stage1_hit_slice": eval_ranking(blend_scores, hit_mask),
            },
        },
        "pass2b_pairwise_visual_duel": {
            "mean_ms_per_single_forward_pass_t4": round(float(np.mean(duel_latencies)), 1),
            "nan_count": duel_nan_count,
            "duel_on_stage1_top2": duel_on_s1,
            "duel_on_blend_top2": duel_on_blend,
        },
    }
    print("[EXP3-T4 SUMMARY]", json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    t_start = time.time()
    sys_info = log_sys_info()

    raw_data_dir = find_input_dir(["pab-audit"])
    bundle = raw_data_dir / "pab_audit_bundle.tar.bin"
    if bundle.exists():
        import tarfile

        data_dir = TMP_DATA / "unpacked_dataset"
        data_dir.mkdir(parents=True, exist_ok=True)
        t_tar = time.time()
        with tarfile.open(bundle, "r") as tf:
            tf.extractall(data_dir)
        print(f"[UNTAR] Extracted {bundle.name} -> {data_dir} in {time.time()-t_tar:.1f}s", flush=True)
    else:
        data_dir = find_input_dir(["pab-audit"], required_file="imgs_0.json")
    siglip_dir = find_input_dir(["siglip2"], required_file="config.json")
    qwen_dir = find_input_dir(["qwen-3-vl"], required_file="config.json")
    print(f"[PATHS]\n  data_dir={data_dir}\n  siglip_dir={siglip_dir}\n  qwen_dir={qwen_dir}", flush=True)

    from transformers import AutoTokenizer

    siglip_tok = AutoTokenizer.from_pretrained(str(siglip_dir))

    full_report = {"sys_info": sys_info}
    full_report["exp1b_10shard_audit"] = run_exp1b_10shard_audit(data_dir, siglip_tok)
    (OUT_DIR / "report.json").write_text(json.dumps(full_report, indent=2))

    exp2a_summary, exp3_cases = run_exp2a_labeled_audit(data_dir, str(siglip_dir), siglip_tok)
    full_report["exp2a_siglip2_labeled"] = exp2a_summary
    (OUT_DIR / "report.json").write_text(json.dumps(full_report, indent=2))

    full_report["exp2b_real_test_audit"] = run_exp2b_real_test_audit(data_dir, str(siglip_dir))
    (OUT_DIR / "report.json").write_text(json.dumps(full_report, indent=2))

    full_report["exp3_qwen3_2b_t4"] = run_exp3_qwen3_2b_t4(str(qwen_dir), exp3_cases)
    full_report["total_runtime_min"] = round((time.time() - t_start) / 60.0, 2)
    (OUT_DIR / "report.json").write_text(json.dumps(full_report, indent=2))
    print(f"\n=== ALL OFFLINE KAGGLE EXPERIMENTS COMPLETE in {full_report['total_runtime_min']} min ===", flush=True)


if __name__ == "__main__":
    main()
