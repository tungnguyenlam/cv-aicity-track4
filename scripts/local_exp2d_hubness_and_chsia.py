#!/usr/bin/env python3
"""
Exp 2D (Local Apple M4 MPS, Low-RAM):
Empirical validation of Stage-1 Hubness Suppression (QB-Norm, CSLS, Dual-Softmax)
and Pillar-3 CH-SIA (Soft-Injective Assignment) prototype on:
  1. Labeled synthetic imgs_0 (3,000 gallery x 1,000 queries) -> exact R@1 / R@12 / mAP
  2. Real PAB2026 test set (36,773 gallery x 1,978 queries) -> collision rate, margins, CPU solve time
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from transformers import AutoModel, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DATA_DIR = Path("data/audit")
IMG_DIR = DATA_DIR / "imgs_0_extracted"
OUT_DIR = Path("runs/exp2_siglip2_audit")
MODEL_ID = "google/siglip2-so400m-patch14-384"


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


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return parts if parts else [text.strip()]


def build_sentence_windows(text: str, tok, max_len: int = 64) -> list[str]:
    sents = split_sentences(text)
    windows: list[str] = []
    cur = ""
    for s in sents:
        cand = f"{cur} {s}".strip() if cur else s
        if len(tok.encode(cand, add_special_tokens=True)) <= max_len:
            cur = cand
        else:
            if cur:
                windows.append(cur)
            cur = s
    if cur:
        windows.append(cur)
    return windows if windows else [text]


def encode_sentence_window_sims(
    captions: list[str],
    img_embs: np.ndarray,
    tok,
    encode_fn,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (baseline_64_sims, sentence_window_mean_max_sims)."""
    tok_lens = np.array([len(tok.encode(c, add_special_tokens=True)) for c in captions])
    trunc_pos = np.where(tok_lens > 64)[0].tolist()

    emb_head = encode_fn(captions)
    base_sims = emb_head @ img_embs.T

    win_texts: list[str] = []
    win_slices: list[tuple[int, int]] = []
    for idx in trunc_pos:
        ws = build_sentence_windows(captions[idx], tok, max_len=64)
        start = len(win_texts)
        win_texts.extend(ws)
        win_slices.append((start, len(win_texts)))

    sw_sims = base_sims.copy()
    if win_texts:
        emb_wins = encode_fn(win_texts)
        all_win_sims = emb_wins @ img_embs.T
        for pos, (s, e) in zip(trunc_pos, win_slices):
            block = all_win_sims[s:e]
            sw_sims[pos] = 0.7 * block.mean(axis=0) + 0.3 * block.max(axis=0)

    return base_sims, sw_sims


def apply_dual_softmax(sims: np.ndarray, temp: float = 0.05) -> np.ndarray:
    """Batch-mode column-wise softmax re-weighting (Dual-Softmax / DSL)."""
    scaled = sims / temp
    scaled = scaled - scaled.max(axis=0, keepdims=True)
    col_prior = np.exp(scaled)
    col_prior = col_prior / (col_prior.sum(axis=0, keepdims=True) + 1e-12)
    return sims * col_prior


def apply_csls_batch(sims: np.ndarray, k: int = 10, alpha: float = 0.5) -> np.ndarray:
    """Batch-mode CSLS: subtract alpha * mean of top-k similarities per gallery image."""
    kk = min(k, sims.shape[0])
    top_k_col = np.partition(sims, -kk, axis=0)[-kk:]
    hub_penalty = top_k_col.mean(axis=0, keepdims=True)
    return sims - alpha * hub_penalty


def apply_qb_norm_streaming(
    sims: np.ndarray,
    qb_sims: np.ndarray,
    k: int = 10,
    alpha: float = 0.5,
    mode: str = "csls",
    temp: float = 0.05,
) -> np.ndarray:
    """
    Streaming-safe Querybank Normalization using a disjoint reference querybank.
    - mode='csls': subtract alpha * mean(top-k querybank sims for each gallery image)
    - mode='dis': Dynamic Inverted Softmax (Bogolin et al., CVPR 2022)
    """
    if mode == "csls":
        kk = min(k, qb_sims.shape[0])
        top_k_col = np.partition(qb_sims, -kk, axis=0)[-kk:]
        hub_penalty = top_k_col.mean(axis=0, keepdims=True)
        return sims - alpha * hub_penalty
    elif mode == "dis":
        # Dynamic Inverted Softmax: penalize gallery items that score high on reference bank
        max_qb = qb_sims.max(axis=0, keepdims=True)
        # Log-sum-exp denominator from querybank
        shifted = (qb_sims - max_qb) / temp
        lse_qb = max_qb + temp * np.log(np.exp(shifted).sum(axis=0, keepdims=True) + 1e-12)
        return sims - alpha * lse_qb
    raise ValueError(mode)


def solve_chsia_top1(
    sims: np.ndarray,
    top_k: int = 20,
    temp: float = 0.015,
    entropy_weighted: bool = True,
) -> tuple[np.ndarray, float]:
    """
    Prototype CH-SIA: Soft-Injective 1-to-1 Top-1 Assignment via Jonker-Volgenant
    (scipy.optimize.linear_sum_assignment) restricted to candidate gallery pool.
    Returns (assigned_gallery_indices, solve_time_ms).
    """
    t0 = time.time()
    n_q, n_g = sims.shape
    kk = min(top_k, n_g)
    part_idx = np.argpartition(-sims, kk, axis=1)[:, :kk]
    part_scores = np.take_along_axis(sims, part_idx, axis=1)

    # Compute normalized Shannon entropy over Top-K softmax probabilities per query
    shifted = (part_scores - part_scores.max(axis=1, keepdims=True)) / temp
    probs = np.exp(shifted)
    probs = probs / (probs.sum(axis=1, keepdims=True) + 1e-12)
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1) / np.log(kk)
    # Confidence weight: confident (low entropy) queries get higher priority weight
    weights = (1.5 - entropy) if entropy_weighted else np.ones(n_q, dtype=np.float32)

    # Restrict columns to union of Top-K gallery indices for speed
    unique_cols = np.unique(part_idx)
    col_map = {int(g): i for i, g in enumerate(unique_cols)}
    n_c = len(unique_cols)

    # Build dense cost matrix over candidate union (maximize weighted prob / score)
    # Use large positive cost for non-candidates
    BIG_COST = 1e4
    cost = np.full((n_q, n_c), BIG_COST, dtype=np.float32)
    for qi in range(n_q):
        w = float(weights[qi])
        for j in range(kk):
            g_idx = int(part_idx[qi, j])
            c_idx = col_map[g_idx]
            # Reward = w * log_prob (or w * score)
            cost[qi, c_idx] = -w * float(part_scores[qi, j])

    row_ind, col_ind = linear_sum_assignment(cost)
    assigned = np.empty(n_q, dtype=np.int64)
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < BIG_COST * 0.5:
            assigned[r] = unique_cols[c]
        else:
            assigned[r] = int(part_idx[r, np.argmax(part_scores[r])])
    solve_ms = (time.time() - t0) * 1000.0
    return assigned, solve_ms


def eval_labeled(sims: np.ndarray, q_indices: list[int], assigned_top1: np.ndarray | None = None) -> dict:
    r1 = r5 = r10 = r12 = 0
    mrr = 0.0
    n = len(q_indices)
    top1_list = []
    for qi, gt in enumerate(q_indices):
        row = sims[qi]
        if assigned_top1 is not None:
            t1 = int(assigned_top1[qi])
            top1_list.append(t1)
            r1 += int(t1 == gt)
            # Re-rank: put assigned_top1 first, then remaining by score
            if t1 == gt:
                rk = 1
            else:
                gt_score = row[gt]
                rk = int(np.sum(row > gt_score)) + 1
                if row[t1] <= gt_score:
                    rk += 1
        else:
            t1 = int(np.argmax(row))
            top1_list.append(t1)
            gt_score = row[gt]
            rk = int(np.sum(row > gt_score)) + 1
            r1 += int(rk == 1)
        r5 += int(rk <= 5)
        r10 += int(rk <= 10)
        r12 += int(rk <= 12)
        mrr += 1.0 / rk

    cnt = Counter(top1_list)
    coll = sum(1 for x in top1_list if cnt[x] > 1)
    return {
        "R@1": round(100.0 * r1 / n, 2),
        "R@5": round(100.0 * r5 / n, 2),
        "R@10": round(100.0 * r10 / n, 2),
        "R@12": round(100.0 * r12 / n, 2),
        "mAP_MRR": round(100.0 * mrr / n, 2),
        "unique_top1": len(cnt),
        "collision_pct": round(100.0 * coll / n, 2),
    }


def eval_unlabeled(sims: np.ndarray, assigned_top1: np.ndarray | None = None) -> dict:
    n_q = sims.shape[0]
    part = np.argpartition(-sims, 2, axis=1)[:, :2]
    p_scores = np.take_along_axis(sims, part, axis=1)
    order = np.argsort(-p_scores, axis=1)
    top2_idx = np.take_along_axis(part, order, axis=1)
    top2_scores = np.take_along_axis(p_scores, order, axis=1)
    margins = top2_scores[:, 0] - top2_scores[:, 1]

    top1_list = assigned_top1.tolist() if assigned_top1 is not None else top2_idx[:, 0].tolist()
    cnt = Counter(top1_list)
    coll = sum(1 for x in top1_list if cnt[x] > 1)
    return {
        "unique_top1": len(cnt),
        "collision_queries": coll,
        "collision_pct": round(100.0 * coll / n_q, 2),
        "margin_p25": round(float(np.percentile(margins, 25)), 5),
        "margin_p50": round(float(np.percentile(margins, 50)), 5),
        "margin_p75": round(float(np.percentile(margins, 75)), 5),
    }


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device.type == "mps" else torch.float32
    model = AutoModel.from_pretrained(MODEL_ID, dtype=dtype, local_files_only=True)
    if hasattr(model, "vision_model"):
        del model.vision_model
    gc.collect()
    model = model.to(device).eval()

    def encode_texts(texts: list[str], bs: int = 32) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                batch = tok(
                    texts[i : i + bs],
                    padding="max_length",
                    truncation=True,
                    max_length=64,
                    return_tensors="pt",
                ).to(device)
                feat = model.get_text_features(**batch)
                if hasattr(feat, "pooler_output"):
                    feat = feat.pooler_output
                feat = torch.nn.functional.normalize(feat.float(), dim=-1)
                outs.append(feat.cpu().numpy().astype(np.float32))
        if device.type == "mps":
            torch.mps.synchronize()
        return np.concatenate(outs, axis=0)

    # --- Load Synthetic imgs_0 (exact Exp 2A/2C split) + Disjoint Querybank ---
    lookup = build_image_lookup(IMG_DIR)
    raw_rows = [json.loads(l) for l in (DATA_DIR / "imgs_0.json").open() if l.strip()]
    seen = set()
    all_rows = []
    for r in raw_rows:
        p = resolve_row_image(r["image"], lookup)
        if p is not None and p not in seen:
            seen.add(p)
            all_rows.append(r)

    rng_gal = np.random.default_rng(42)
    all_norm = [i for i, r in enumerate(all_rows) if not r.get("anomaly")]
    all_anom = [i for i, r in enumerate(all_rows) if r.get("anomaly")]
    sel_idx = sorted(
        rng_gal.choice(all_norm, size=min(1500, len(all_norm)), replace=False).tolist()
        + rng_gal.choice(all_anom, size=min(1500, len(all_anom)), replace=False).tolist()
    )
    sel_set = set(sel_idx)
    rows = [all_rows[i] for i in sel_idx]

    # Disjoint reference querybank from remaining imgs_0 captions (2,000 captions)
    unused_rows = [all_rows[i] for i in range(len(all_rows)) if i not in sel_set]
    rng_qb = np.random.default_rng(999)
    qb_idx = rng_qb.choice(len(unused_rows), size=min(2000, len(unused_rows)), replace=False)
    qb_caps = [unused_rows[i]["caption"] for i in qb_idx]

    rng = np.random.default_rng(123)
    norm_idx = [i for i, r in enumerate(rows) if not r.get("anomaly")]
    anom_idx = [i for i, r in enumerate(rows) if r.get("anomaly")]
    q_indices = (
        rng.choice(norm_idx, size=min(500, len(norm_idx)), replace=False).tolist()
        + rng.choice(anom_idx, size=min(500, len(anom_idx)), replace=False).tolist()
    )
    syn_q_caps = [rows[i]["caption"] for i in q_indices]

    # Real PAB2026 test queries
    real_queries = [json.loads(l) for l in (DATA_DIR / "query_text.json").open() if l.strip()]
    real_q_caps = [q["caption"] for q in real_queries]

    print("[EXP2D] Encoding query texts (syn 1k, qb 2k, real 1,978)...", flush=True)
    t0 = time.time()
    syn_img_embs = np.load(OUT_DIR / "imgs0_3k_siglip2_embs.npy").astype(np.float32)
    real_img_embs = np.load(OUT_DIR / "real_gallery_siglip2_embs.npy").astype(np.float32)

    qb_embs = encode_texts(qb_caps)
    syn_base_sims, syn_sw_sims = encode_sentence_window_sims(syn_q_caps, syn_img_embs, tok, encode_texts)
    real_base_sims, real_sw_sims = encode_sentence_window_sims(real_q_caps, real_img_embs, tok, encode_texts)

    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"[EXP2D] Text encoding finished in {time.time() - t0:.1f}s", flush=True)

    # Precompute querybank sims
    qb_syn_sims = qb_embs @ syn_img_embs.T
    qb_real_sims = qb_embs @ real_img_embs.T

    # --- PART 1: Labeled Synthetic 3k Benchmark ---
    print("\n=== PART 1: Synthetic 3k Labeled Benchmark (n=1,000) ===", flush=True)
    syn_results = {}
    syn_variants = [
        ("B0_base64", syn_base_sims),
        ("B1_sent_window", syn_sw_sims),
        ("B1+QB_CSLS_k10_a0.3_stream", apply_qb_norm_streaming(syn_sw_sims, qb_syn_sims, k=10, alpha=0.3, mode="csls")),
        ("B1+QB_CSLS_k10_a0.5_stream", apply_qb_norm_streaming(syn_sw_sims, qb_syn_sims, k=10, alpha=0.5, mode="csls")),
        ("B1+QB_CSLS_k20_a0.5_stream", apply_qb_norm_streaming(syn_sw_sims, qb_syn_sims, k=20, alpha=0.5, mode="csls")),
        ("B1+QB_DIS_t0.05_a0.5_stream", apply_qb_norm_streaming(syn_sw_sims, qb_syn_sims, alpha=0.5, mode="dis", temp=0.05)),
        ("B1+CSLS_batch_k10_a0.5", apply_csls_batch(syn_sw_sims, k=10, alpha=0.5)),
        ("B1+DSL_batch_t0.05", apply_dual_softmax(syn_sw_sims, temp=0.05)),
        ("B1+DSL_batch_t0.02", apply_dual_softmax(syn_sw_sims, temp=0.02)),
    ]
    for name, mat in syn_variants:
        res = eval_labeled(mat, q_indices)
        syn_results[name] = res
        print(
            f"  {name:30s} | R@1={res['R@1']:5.2f} R@5={res['R@5']:5.2f} R@12={res['R@12']:5.2f} "
            f"mAP={res['mAP_MRR']:5.2f} | Coll={res['collision_pct']:5.2f}%",
            flush=True,
        )

    # CH-SIA on top of best streaming & batch variants
    for base_name, mat in [
        ("B1_sent_window", syn_sw_sims),
        ("B1+QB_CSLS_k10_a0.5_stream", syn_variants[3][1]),
        ("B1+DSL_batch_t0.02", syn_variants[8][1]),
    ]:
        assigned_uw, ms_uw = solve_chsia_top1(mat, top_k=20, entropy_weighted=False)
        res_uw = eval_labeled(mat, q_indices, assigned_top1=assigned_uw)
        res_uw["solve_ms"] = round(ms_uw, 1)
        syn_results[f"{base_name}+SIA_unweighted"] = res_uw

        assigned_ew, ms_ew = solve_chsia_top1(mat, top_k=20, entropy_weighted=True)
        res_ew = eval_labeled(mat, q_indices, assigned_top1=assigned_ew)
        res_ew["solve_ms"] = round(ms_ew, 1)
        syn_results[f"{base_name}+CHSIA_entropy"] = res_ew
        print(
            f"  {base_name + '+CHSIA':30s} | R@1={res_ew['R@1']:5.2f} R@5={res_ew['R@5']:5.2f} "
            f"mAP={res_ew['mAP_MRR']:5.2f} | Coll={res_ew['collision_pct']:5.2f}% | {ms_ew:.1f}ms",
            flush=True,
        )

    # --- PART 2: Real PAB2026 Test Set (36,773 gallery x 1,978 queries) ---
    print("\n=== PART 2: Real PAB2026 Test Set (36,773 gallery x 1,978 queries) ===", flush=True)
    real_results = {}
    real_variants = [
        ("B0_base64", real_base_sims),
        ("B1_sent_window", real_sw_sims),
        ("B1+QB_CSLS_k10_a0.3_stream", apply_qb_norm_streaming(real_sw_sims, qb_real_sims, k=10, alpha=0.3, mode="csls")),
        ("B1+QB_CSLS_k10_a0.5_stream", apply_qb_norm_streaming(real_sw_sims, qb_real_sims, k=10, alpha=0.5, mode="csls")),
        ("B1+QB_DIS_t0.05_a0.5_stream", apply_qb_norm_streaming(real_sw_sims, qb_real_sims, alpha=0.5, mode="dis", temp=0.05)),
        ("B1+CSLS_batch_k10_a0.5", apply_csls_batch(real_sw_sims, k=10, alpha=0.5)),
        ("B1+DSL_batch_t0.05", apply_dual_softmax(real_sw_sims, temp=0.05)),
        ("B1+DSL_batch_t0.02", apply_dual_softmax(real_sw_sims, temp=0.02)),
    ]
    base_top1 = np.argmax(real_sw_sims, axis=1)
    for name, mat in real_variants:
        res = eval_unlabeled(mat)
        t1 = np.argmax(mat, axis=1)
        res["top1_flip_vs_B1_pct"] = round(100.0 * float((t1 != base_top1).mean()), 2)
        real_results[name] = res
        print(
            f"  {name:30s} | UniqTop1={res['unique_top1']:4d} | Coll={res['collision_pct']:5.2f}% "
            f"({res['collision_queries']:3d}) | p50_m={res['margin_p50']:.5f} | flip={res['top1_flip_vs_B1_pct']:5.2f}%",
            flush=True,
        )

    # CH-SIA CPU solve time on full 1,978 x 36,773 real test
    for base_name, mat in [
        ("B1_sent_window", real_sw_sims),
        ("B1+QB_CSLS_k10_a0.5_stream", real_variants[3][1]),
        ("B1+DSL_batch_t0.02", real_variants[7][1]),
    ]:
        assigned_ew, ms_ew = solve_chsia_top1(mat, top_k=20, entropy_weighted=True)
        res_ew = eval_unlabeled(mat, assigned_top1=assigned_ew)
        res_ew["solve_ms"] = round(ms_ew, 1)
        res_ew["top1_flip_vs_B1_pct"] = round(100.0 * float((assigned_ew != base_top1).mean()), 2)
        real_results[f"{base_name}+CHSIA_entropy"] = res_ew
        print(
            f"  {base_name + '+CHSIA':30s} | UniqTop1={res_ew['unique_top1']:4d} | Coll={res_ew['collision_pct']:5.2f}% "
            f"| flip={res_ew['top1_flip_vs_B1_pct']:5.2f}% | {ms_ew:.1f}ms",
            flush=True,
        )

    out_path = OUT_DIR / "exp2d_hubness_and_chsia.json"
    out_path.write_text(json.dumps({"synthetic_3k": syn_results, "real_pab2026": real_results}, indent=2))
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
