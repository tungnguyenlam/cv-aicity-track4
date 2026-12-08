#!/usr/bin/env python3
"""
Local Apple M4 MPS / CUDA runner for Exp 1B + Exp 2A:
  - Exp 1B: 10-shard PAB metadata + exact SigLIP2-SO400M-384 64-token truncation audit
  - Exp 2A: Zero-shot SigLIP2-SO400M-384 retrieval, truncation impact, failure taxonomy,
            margin calibration, uncertainty routing capture, and embedding-mined counterfactuals
            on labeled imgs_0 (~13.6k images, 2,000 stratified queries).
            Caches embeddings & exports 100 hard routed queries (exp3_routed_cases.json).
"""

from __future__ import annotations

import gc
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DATA_DIR = Path("data/audit")
IMG_DIR = DATA_DIR / "imgs_0_extracted"
OUT_DIR = Path("runs/exp2_siglip2_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ID = "google/siglip2-so400m-patch14-384"


def norm_str(s: str | None) -> str:
    return " ".join((s or "").strip().lower().split())


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_exp1b(siglip_tok) -> dict:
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
        fp = DATA_DIR / f"imgs_{si}.json"
        rows = [json.loads(l) for l in fp.open() if l.strip()]
        total_rows += len(rows)
        by_sub_idx: dict[tuple[str, str], dict] = {}
        caps_batch = []

        for r in rows:
            parts = r["image"].split("/")
            subdir = parts[-2] if len(parts) >= 2 else "unknown"
            stem = Path(parts[-1]).stem
            subdir_counter[subdir] += 1
            slot_set.add(f"{subdir}/{stem}")
            by_sub_idx[(subdir, stem)] = r

            sc = norm_str(r.get("scene"))
            scene_counter[sc] += 1
            if r.get("anomaly"):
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

        enc = siglip_tok(caps_batch, add_special_tokens=True, truncation=False)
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

    test_queries = [json.loads(l) for l in (DATA_DIR / "query_text.json").open() if l.strip()]
    test_caps = [q["caption"] for q in test_queries]
    test_enc = siglip_tok(test_caps, add_special_tokens=True, truncation=False)
    test_tok_lens = [len(ids) for ids in test_enc["input_ids"]]
    test_word_lens = [len(c.split()) for c in test_caps]

    tr_t = np.array(train_tok_lens)
    te_t = np.array(test_tok_lens)

    res = {
        "shards_audited": 10,
        "total_rows": total_rows,
        "avg_rows_per_shard": round(total_rows / 10.0, 1),
        "projected_total_75_shards": round(total_rows / 10.0 * 75),
        "subdir_counts": dict(subdir_counter),
        "unique_prompt_slots_10shards": len(slot_set),
        "mean_gens_per_slot_10shards": round(total_rows / len(slot_set), 2),
        "projected_gens_per_slot_75shards": round((total_rows / len(slot_set)) * 7.5, 1),
        "unique_actions_10shards": len(action_counter),
        "unique_scenes_10shards": len(scene_counter),
        "unique_action_scene_strata_10shards": len(action_scene_strata),
        "top_10_anomaly_actions": anomaly_counter.most_common(10),
        "top_10_normal_actions": normal_counter.most_common(10),
        "falling_share_of_all_pct": round(100.0 * anomaly_counter.get("falling", 0) / total_rows, 2),
        "falling_share_of_anomaly_pct": round(
            100.0 * anomaly_counter.get("falling", 0) / sum(anomaly_counter.values()), 2
        ),
        "goal_full_shared_idx_pairs": gf_pairs_total,
        "goal_full_same_scene_pct": round(100.0 * gf_same_scene / max(gf_pairs_total, 1), 2),
        "goal_full_diff_action_pct": round(100.0 * gf_diff_action / max(gf_pairs_total, 1), 2),
        "saturation_curve": saturation,
        "exact_siglip2_tokenization": {
            "model_max_length": getattr(siglip_tok, "model_max_length", 64),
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


def build_image_lookup(img_dir: Path) -> dict[str, Path]:
    lookup: dict[str, Path] = {}
    img_exts = {".jpg", ".jpeg", ".png", ".webp"}
    for p in img_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in img_exts:
            parts = p.relative_to(img_dir).parts
            if len(parts) >= 2:
                lookup[f"{parts[-2]}/{p.stem}"] = p
            lookup[p.stem] = p
    return lookup


def resolve_row_image(img_field: str, lookup: dict[str, Path]) -> Path | None:
    parts = img_field.replace("\\", "/").split("/")
    stem = Path(parts[-1]).stem
    if len(parts) >= 2 and f"{parts[-2]}/{stem}" in lookup:
        return lookup[f"{parts[-2]}/{stem}"]
    return lookup.get(stem)


def load_rgb(p: Path) -> Image.Image:
    return Image.open(p).convert("RGB")


def main() -> None:
    t_start = time.time()
    device = get_device()
    dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
    print(f"[SYS] device={device}, dtype={dtype}, torch={torch.__version__}", flush=True)

    siglip_tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if not (OUT_DIR / "exp1b_report.json").exists():
        exp1b = run_exp1b(siglip_tok)
        (OUT_DIR / "exp1b_report.json").write_text(json.dumps(exp1b, indent=2))
    else:
        print("[EXP1B] Using existing runs/exp2_siglip2_audit/exp1b_report.json", flush=True)

    # ---------------- EXP 2A ----------------
    print("\n=== EXP 2A: Zero-Shot SigLIP2-SO400M-384 on Stratified imgs_0 Gallery (3,000 imgs / 1,000 queries) ===", flush=True)
    lookup = build_image_lookup(IMG_DIR)
    raw_rows = [json.loads(l) for l in (DATA_DIR / "imgs_0.json").open() if l.strip()]
    seen = set()
    all_rows, all_paths = [], []
    for r in raw_rows:
        p = resolve_row_image(r["image"], lookup)
        if p is not None and p not in seen:
            seen.add(p)
            all_rows.append(r)
            all_paths.append(p)
    print(f"[EXP2A] Matched {len(all_rows)} / {len(raw_rows)} rows", flush=True)

    # Stratified 3,000-image gallery (1,500 normal + 1,500 anomaly) for fast M4 MPS execution
    rng_gal = np.random.default_rng(42)
    all_norm = [i for i, r in enumerate(all_rows) if not r.get("anomaly")]
    all_anom = [i for i, r in enumerate(all_rows) if r.get("anomaly")]
    sel_idx = sorted(
        rng_gal.choice(all_norm, size=min(1500, len(all_norm)), replace=False).tolist()
        + rng_gal.choice(all_anom, size=min(1500, len(all_anom)), replace=False).tolist()
    )
    rows = [all_rows[i] for i in sel_idx]
    paths = [all_paths[i] for i in sel_idx]
    print(f"[EXP2A] Stratified gallery: {len(rows)} images (1500 normal + 1500 anomaly)", flush=True)

    emb_cache = OUT_DIR / "imgs0_3k_siglip2_embs.npy"
    model = AutoModel.from_pretrained(MODEL_ID, dtype=dtype, local_files_only=True).to(device).eval()

    if emb_cache.exists():
        img_embs = np.load(emb_cache)
        enc_img_s = 0.0
        print(f"[EXP2A] Loaded cached embeddings {img_embs.shape}", flush=True)
    else:
        img_proc = AutoImageProcessor.from_pretrained(MODEL_ID, local_files_only=True, use_fast=True)
        embs = []
        bs = 16
        t0 = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=4) as pool, torch.no_grad():
            for i in range(0, len(paths), bs):
                batch_imgs = list(pool.map(load_rgb, paths[i : i + bs]))
                pv = img_proc(images=batch_imgs, return_tensors="pt")["pixel_values"].to(device, dtype=dtype)
                feat = model.get_image_features(pixel_values=pv)
                if hasattr(feat, "pooler_output"):
                    feat = feat.pooler_output
                feat = torch.nn.functional.normalize(feat.float(), dim=-1)
                embs.append(feat.cpu().numpy().astype(np.float16))
                done += pv.shape[0]
                if done % 320 == 0 or done == len(paths):
                    if device.type == "mps":
                        torch.mps.synchronize()
                    el = time.time() - t0
                    print(f"[EXP2A IMG] {done}/{len(paths)} ({done/el:.1f} img/s, elapsed {el:.1f}s)", flush=True)
        if device.type == "mps":
            torch.mps.synchronize()
        enc_img_s = time.time() - t0
        img_embs = np.concatenate(embs, axis=0)
        np.save(emb_cache, img_embs)

    # 1,000 stratified queries (500 normal + 500 anomaly)
    rng = np.random.default_rng(123)
    norm_idx = [i for i, r in enumerate(rows) if not r.get("anomaly")]
    anom_idx = [i for i, r in enumerate(rows) if r.get("anomaly")]
    q_indices = (
        rng.choice(norm_idx, size=min(500, len(norm_idx)), replace=False).tolist()
        + rng.choice(anom_idx, size=min(500, len(anom_idx)), replace=False).tolist()
    )
    q_captions = [rows[i]["caption"] for i in q_indices]
    q_tok_lens = [len(ids) for ids in siglip_tok(q_captions, add_special_tokens=True, truncation=False)["input_ids"]]

    t_txt = time.time()
    txt_embs_list = []
    with torch.no_grad():
        for i in range(0, len(q_captions), 64):
            batch = siglip_tok(
                q_captions[i : i + 64], padding="max_length", truncation=True, max_length=64, return_tensors="pt"
            ).to(device)
            feat = model.get_text_features(**batch)
            if hasattr(feat, "pooler_output"):
                feat = feat.pooler_output
            feat = torch.nn.functional.normalize(feat.float(), dim=-1)
            txt_embs_list.append(feat.cpu().numpy().astype(np.float16))
    if device.type == "mps":
        torch.mps.synchronize()
    enc_txt_s = time.time() - t_txt
    txt_embs = np.concatenate(txt_embs_list, axis=0)

    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # Retrieval matmul
    t_s0 = time.time()
    G_f = img_embs.astype(np.float32)
    Q_f = txt_embs.astype(np.float32)
    sims = Q_f @ G_f.T
    search_ms = (time.time() - t_s0) * 1000.0

    n_q = len(q_indices)
    ranks = np.empty(n_q, dtype=np.int32)
    margins = np.empty(n_q, dtype=np.float32)
    top1_ids = np.empty(n_q, dtype=np.int32)
    top12_ids = np.empty((n_q, 12), dtype=np.int32)
    top12_scores = np.empty((n_q, 12), dtype=np.float32)

    for qi, gt_idx in enumerate(q_indices):
        row_s = sims[qi]
        ranks[qi] = int((row_s > row_s[gt_idx]).sum()) + 1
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
    fail_total = fail_same_scene = fail_same_action = fail_diff_action = 0
    fail_normal_anomaly_flip = fail_same_scene_diff_action = fail_high_vis_sim_diff_action = 0
    for qi, gt_idx in enumerate(q_indices):
        if ranks[qi] == 1:
            continue
        fail_total += 1
        pred_idx = int(top1_ids[qi])
        rg, rp = rows[gt_idx], rows[pred_idx]
        sg, sp = norm_str(rg.get("scene")), norm_str(rp.get("scene"))
        ag = norm_str(rg.get("anomaly") or rg.get("normal"))
        ap = norm_str(rp.get("anomaly") or rp.get("normal"))
        if sg == sp and sg != "":
            fail_same_scene += 1
        if ag == ap:
            fail_same_action += 1
        else:
            fail_diff_action += 1
            if sg == sp and sg != "":
                fail_same_scene_diff_action += 1
            if float(np.dot(G_f[gt_idx], G_f[pred_idx])) >= 0.70:
                fail_high_vis_sim_diff_action += 1
        if bool(rg.get("anomaly")) != bool(rp.get("anomaly")):
            fail_normal_anomaly_flip += 1

    # Margin calibration
    m_order = np.argsort(margins)
    margin_buckets = []
    for lo, hi in [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]:
        sl = m_order[int(n_q * lo / 100) : int(n_q * hi / 100)]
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

    # Embedding-mined counterfactuals (image-image NN with different action)
    print("[EXP2A] Mining visual counterfactuals via frozen SigLIP2 image-image NN...", flush=True)
    G_t = torch.from_numpy(G_f).to(device)
    cf_pairs = 0
    cf_sims = []
    cf_same_scene = 0
    for start in range(0, len(rows), 1024):
        end = min(start + 1024, len(rows))
        sub = (G_t[start:end] @ G_t.T).cpu().numpy()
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
                    sv = float(sub[bi, cand])
                    cf_sims.append(sv)
                    if sv >= 0.75:
                        cf_pairs += 1
                    if norm_str(rows[cand].get("scene")) == sg:
                        cf_same_scene += 1
                    break
    del G_t
    if device.type == "mps":
        torch.mps.empty_cache()

    # Export 60 hard routed queries for Exp 3 (bottom-40% margin, GT in Top-10; 42 misses + 18 hits)
    routed_pool = [int(idx) for idx in m_order[: int(n_q * 0.40)] if ranks[idx] <= 10]
    missed_pool = [idx for idx in routed_pool if ranks[idx] > 1]
    hit_pool = [idx for idx in routed_pool if ranks[idx] == 1]
    selected_qi = missed_pool[:42] + hit_pool[:18]
    if len(selected_qi) < 60:
        extra = [idx for idx in routed_pool if idx not in set(selected_qi)]
        selected_qi.extend(extra[: 60 - len(selected_qi)])
    selected_qi = selected_qi[:60]

    exp3_cases = []
    for qi in selected_qi:
        gt_idx = q_indices[qi]
        cands = top12_ids[qi][:10].tolist()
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
                "gt_tok_len": q_tok_lens[qi],
                "gt_rank_stage1": int(ranks[qi]),
                "stage1_margin": float(margins[qi]),
                "cand_indices": cands,
                "cand_image_rels": [rows[c]["image"] for c in cands],
                "cand_scores_stage1": [float(s) for s in top12_scores[qi][:10].tolist()],
                "cand_actions": [rows[c].get("anomaly") or rows[c].get("normal") for c in cands],
            }
        )
    (OUT_DIR / "exp3_routed_cases.json").write_text(json.dumps(exp3_cases, indent=2))

    exp2a = {
        "model": MODEL_ID,
        "device": str(device),
        "gallery_size": len(rows),
        "query_size": n_q,
        "encode_gallery_time_s": round(enc_img_s, 1),
        "gallery_throughput_img_per_s": round(len(rows) / enc_img_s, 1) if enc_img_s > 0 else None,
        "encode_queries_time_s": round(enc_txt_s, 2),
        "matmul_search_ms": round(search_ms, 1),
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
            "pct_with_diff_action_nn_vis_sim_ge075": round(100.0 * cf_pairs / len(rows), 2),
            "mean_diff_action_nn_vis_sim": round(float(np.mean(cf_sims)), 4),
            "p90_diff_action_nn_vis_sim": round(float(np.percentile(cf_sims, 90)), 4),
            "same_scene_pct_among_mined_nn": round(100.0 * cf_same_scene / max(len(cf_sims), 1), 2),
        },
        "total_runtime_min": round((time.time() - t_start) / 60.0, 2),
    }
    (OUT_DIR / "exp2a_report.json").write_text(json.dumps(exp2a, indent=2))
    print("[EXP2A SUMMARY]", json.dumps(exp2a, indent=2), flush=True)


if __name__ == "__main__":
    main()
