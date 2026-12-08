#!/usr/bin/env python3
"""
Exp 2C (Low-RAM, Zero-Swap Local Apple M4 MPS):
  1. Zero-training Stage-1 long-query fusion ablation on cached Exp 2A 3k gallery (text-only, bs=16, <2.2 GB RAM).
  2. Real-test Sim2Real linguistic perturbation (`change`) × 64-tok truncation audit.
  3. Action×Scene stratified core-set curation retention curve (10-shard audit -> 75-shard projection).
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DATA_DIR = Path("data/audit")
IMG_DIR = DATA_DIR / "imgs_0_extracted"
OUT_DIR = Path("runs/exp2_siglip2_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)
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


def eval_sims(sims: np.ndarray, q_indices: list[int], mask: np.ndarray | None = None) -> dict:
    r1 = r5 = r10 = r12 = 0
    mrr = 0.0
    margins = []
    n = 0
    for qi, gt in enumerate(q_indices):
        if mask is not None and not mask[qi]:
            continue
        row = sims[qi]
        gt_score = row[gt]
        rk = int(np.sum(row > gt_score)) + 1
        r1 += int(rk == 1)
        r5 += int(rk <= 5)
        r10 += int(rk <= 10)
        r12 += int(rk <= 12)
        mrr += 1.0 / rk
        top2 = np.partition(row, -2)[-2:]
        margins.append(float(top2[1] - top2[0]))
        n += 1
    return {
        "n": n,
        "R@1": round(100.0 * r1 / max(n, 1), 2),
        "R@5": round(100.0 * r5 / max(n, 1), 2),
        "R@10": round(100.0 * r10 / max(n, 1), 2),
        "R@12": round(100.0 * r12 / max(n, 1), 2),
        "mAP_MRR": round(100.0 * mrr / max(n, 1), 2),
        "median_margin": round(float(np.median(margins)), 5) if margins else 0.0,
    }


def run_text_fusion_ablation(tok) -> dict:
    print("=== PART 1: Low-RAM Stage-1 Long-Query Fusion Ablation (bs=16, cached 3k img embs) ===", flush=True)
    lookup = build_image_lookup(IMG_DIR)
    raw_rows = [json.loads(l) for l in (DATA_DIR / "imgs_0.json").open() if l.strip()]
    seen = set()
    all_rows = []
    for r in raw_rows:
        p = resolve_row_image(r["image"], lookup)
        if p is not None and p not in seen:
            seen.add(p)
            all_rows.append(r)

    # Exact Exp 2A gallery & query split (seeds 42 and 123)
    rng_gal = np.random.default_rng(42)
    all_norm = [i for i, r in enumerate(all_rows) if not r.get("anomaly")]
    all_anom = [i for i, r in enumerate(all_rows) if r.get("anomaly")]
    sel_idx = sorted(
        rng_gal.choice(all_norm, size=min(1500, len(all_norm)), replace=False).tolist()
        + rng_gal.choice(all_anom, size=min(1500, len(all_anom)), replace=False).tolist()
    )
    rows = [all_rows[i] for i in sel_idx]

    rng = np.random.default_rng(123)
    norm_idx = [i for i, r in enumerate(rows) if not r.get("anomaly")]
    anom_idx = [i for i, r in enumerate(rows) if r.get("anomaly")]
    q_indices = (
        rng.choice(norm_idx, size=min(500, len(norm_idx)), replace=False).tolist()
        + rng.choice(anom_idx, size=min(500, len(anom_idx)), replace=False).tolist()
    )
    q_caps = [rows[i]["caption"] for i in q_indices]
    q_tok_ids = [tok.encode(c, add_special_tokens=False) for c in q_caps]
    q_tok_lens = np.array([len(tok.encode(c, add_special_tokens=True)) for c in q_caps])
    trunc_mask = q_tok_lens > 64
    short_mask = ~trunc_mask
    print(f"[EXP2C] Queries={len(q_caps)} | short<=64: {int(short_mask.sum())} | truncated>64: {int(trunc_mask.sum())}", flush=True)

    img_embs = np.load(OUT_DIR / "imgs0_3k_siglip2_embs.npy").astype(np.float32)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device.type == "mps" else torch.float32
    model = AutoModel.from_pretrained(MODEL_ID, dtype=dtype, local_files_only=True)
    # Free vision tower immediately to keep Mac mini RAM tiny (<1.5 GB)
    if hasattr(model, "vision_model"):
        del model.vision_model
    gc.collect()
    model = model.to(device).eval()

    def encode_texts(texts: list[str], bs: int = 16) -> np.ndarray:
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

    t0 = time.time()
    # 1. Baseline head [0:64]
    emb_head = encode_texts(q_caps, bs=16)

    # Prepare chunk-2 [64:128] and sliding tail [-63:] texts ONLY for truncated queries (328 queries)
    trunc_pos = np.where(trunc_mask)[0].tolist()
    chunk2_texts = []
    tail64_texts = []
    for idx in trunc_pos:
        ids = q_tok_ids[idx]
        c2 = ids[63:126] if len(ids) > 63 else ids[-63:]
        t64 = ids[-63:]
        chunk2_texts.append(tok.decode(c2, skip_special_tokens=True))
        tail64_texts.append(tok.decode(t64, skip_special_tokens=True))

    emb_chunk2_trunc = encode_texts(chunk2_texts, bs=16)
    emb_tail64_trunc = encode_texts(tail64_texts, bs=16)

    # Prepare sentence-grouped windows for truncated queries
    win_texts = []
    win_slices = []
    for idx in trunc_pos:
        ws = build_sentence_windows(q_caps[idx], tok, max_len=64)
        start = len(win_texts)
        win_texts.extend(ws)
        win_slices.append((start, len(win_texts)))
    emb_wins_flat = encode_texts(win_texts, bs=16)

    enc_s = time.time() - t0
    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    def norm_rows(x: np.ndarray) -> np.ndarray:
        return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)

    # Build fused embedding matrices
    strategies: dict[str, np.ndarray] = {}
    strategies["baseline_64"] = emb_head @ img_embs.T

    for name, sec_emb, w_head in [
        ("two_chunk_50_50", emb_chunk2_trunc, 0.50),
        ("two_chunk_65_35", emb_chunk2_trunc, 0.65),
        ("two_chunk_75_25", emb_chunk2_trunc, 0.75),
        ("sliding_head_tail_50_50", emb_tail64_trunc, 0.50),
        ("sliding_head_tail_65_35", emb_tail64_trunc, 0.65),
        ("sliding_head_tail_75_25", emb_tail64_trunc, 0.75),
    ]:
        fused = emb_head.copy()
        fused[trunc_pos] = norm_rows(w_head * emb_head[trunc_pos] + (1.0 - w_head) * sec_emb)
        strategies[name] = fused @ img_embs.T

    # Sentence-window mean embedding fusion
    emb_sent_mean = emb_head.copy()
    for pos, (s, e) in zip(trunc_pos, win_slices):
        emb_sent_mean[pos] = norm_rows(emb_wins_flat[s:e].mean(axis=0, keepdims=True))[0]
    strategies["sentence_window_mean"] = emb_sent_mean @ img_embs.T

    # Sentence-window score-level fusion (0.7 mean + 0.3 max)
    sims_sent_score = strategies["baseline_64"].copy()
    all_win_sims = emb_wins_flat @ img_embs.T
    for pos, (s, e) in zip(trunc_pos, win_slices):
        block = all_win_sims[s:e]
        sims_sent_score[pos] = 0.7 * block.mean(axis=0) + 0.3 * block.max(axis=0)
    strategies["sentence_window_score_mean_max"] = sims_sent_score

    # Head + sliding-tail score-level fusion (0.65 head + 0.35 tail)
    sims_ht_score = strategies["baseline_64"].copy()
    sims_tail = emb_tail64_trunc @ img_embs.T
    sims_ht_score[trunc_pos] = 0.65 * sims_ht_score[trunc_pos] + 0.35 * sims_tail
    strategies["sliding_head_tail_score_65_35"] = sims_ht_score

    results = {}
    for name, sim_mat in strategies.items():
        results[name] = {
            "overall": eval_sims(sim_mat, q_indices),
            "truncated_gt64": eval_sims(sim_mat, q_indices, trunc_mask),
            "short_le64": eval_sims(sim_mat, q_indices, short_mask),
        }
        ov = results[name]["overall"]
        tr = results[name]["truncated_gt64"]
        print(
            f"  {name:32s} | Overall R@1={ov['R@1']:5.2f} R@12={ov['R@12']:5.2f} mAP={ov['mAP_MRR']:5.2f} "
            f"| Trunc>64 R@1={tr['R@1']:5.2f} R@12={tr['R@12']:5.2f} mAP={tr['mAP_MRR']:5.2f}",
            flush=True,
        )

    return {
        "encode_time_s": round(enc_s, 2),
        "n_queries": len(q_caps),
        "n_truncated_gt64": int(trunc_mask.sum()),
        "strategies": results,
    }


def run_sim2real_and_coreset_audit(tok) -> dict:
    print("\n=== PART 2: Real-Test Sim2Real Perturbation & Action×Scene Core-Set Curve ===", flush=True)
    test_queries = [json.loads(l) for l in (DATA_DIR / "query_text.json").open() if l.strip()]
    by_change: dict[str, list[int]] = defaultdict(list)
    for q in test_queries:
        ch = str(q.get("change", "unknown"))
        tlen = len(tok.encode(q["caption"], add_special_tokens=True))
        by_change[ch].append(tlen)

    change_summary = {}
    for ch, lens in sorted(by_change.items(), key=lambda kv: -len(kv[1])):
        arr = np.array(lens)
        change_summary[ch] = {
            "count": int(len(arr)),
            "share_pct": round(100.0 * len(arr) / len(test_queries), 2),
            "tok_mean": round(float(arr.mean()), 2),
            "tok_p90": round(float(np.percentile(arr, 90)), 1),
            "pct_gt_64": round(100.0 * float((arr > 64).mean()), 2),
        }

    # Action×Scene Core-Set simulation on 10 shards (135,490 rows -> scale factor 7.5x for 75 shards)
    strata_counts: Counter[tuple[str, str]] = Counter()
    action_counts: Counter[str] = Counter()
    total_rows = 0
    for s in range(10):
        p = DATA_DIR / f"imgs_{s}.json"
        if not p.exists():
            continue
        with p.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                act = str(r.get("anomaly") or r.get("normal") or "").strip().lower()
                scn = str(r.get("scene") or "").strip().lower()
                strata_counts[(act, scn)] += 1
                action_counts[act] += 1
                total_rows += 1

    # Simulate cap-per-stratum + Falling cap
    # Target 75-shard budgets: 50k, 100k, 150k, 200k => 10-shard budgets: 6667, 13333, 20000, 26667
    coreset_curve = []
    all_actions = len(action_counts)
    all_strata = len(strata_counts)
    for budget_75k in [50_000, 100_000, 150_000, 200_000, 250_000]:
        budget_10 = int(round(budget_75k / 7.5))
        falling_cap = int(round(0.10 * budget_10))  # cap Falling <= 10%
        # Greedy round-robin across strata (1 per stratum first, then 2, etc.)
        alloc: Counter[tuple[str, str]] = Counter()
        remaining = budget_10
        falling_used = 0
        # Sort strata: rare actions first so tail actions get priority
        strata_sorted = sorted(strata_counts.keys(), key=lambda k: (action_counts[k[0]], strata_counts[k]))
        round_cap = 1
        while remaining > 0:
            progressed = False
            for k in strata_sorted:
                if remaining <= 0:
                    break
                if alloc[k] >= strata_counts[k] or alloc[k] >= round_cap:
                    continue
                is_fall = k[0] == "falling"
                if is_fall and falling_used >= falling_cap:
                    continue
                alloc[k] += 1
                remaining -= 1
                if is_fall:
                    falling_used += 1
                progressed = True
            if not progressed:
                break
            round_cap += 1

        kept_actions = len({k[0] for k, v in alloc.items() if v > 0})
        kept_strata = len([k for k, v in alloc.items() if v > 0])
        kept_total = sum(alloc.values())
        coreset_curve.append(
            {
                "projected_75shard_budget": budget_75k,
                "sim_10shard_budget": kept_total,
                "data_reduction_pct": round(100.0 * (1.0 - kept_total / total_rows), 2),
                "unique_actions_retained_pct": round(100.0 * kept_actions / all_actions, 2),
                "unique_strata_retained_pct": round(100.0 * kept_strata / all_strata, 2),
                "falling_share_pct": round(100.0 * falling_used / max(kept_total, 1), 2),
                "max_samples_per_stratum": max(alloc.values()) if alloc else 0,
            }
        )

    print("[EXP2C CORESET]", json.dumps(coreset_curve, indent=2), flush=True)
    return {
        "real_test_change_truncation_breakdown": change_summary,
        "coreset_10shard_total_rows": total_rows,
        "coreset_10shard_unique_actions": all_actions,
        "coreset_10shard_unique_strata": all_strata,
        "coreset_retention_curve_falling_cap_10pct": coreset_curve,
    }


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    out_path = OUT_DIR / "exp2c_text_fusion_and_coreset.json"
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        part1 = prev["text_fusion_ablation"]
        print("[EXP2C] Reusing cached Part 1 text_fusion_ablation", flush=True)
    else:
        part1 = run_text_fusion_ablation(tok)
    part2 = run_sim2real_and_coreset_audit(tok)
    report = {"text_fusion_ablation": part1, "sim2real_and_coreset": part2}
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
