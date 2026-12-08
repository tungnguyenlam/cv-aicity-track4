#!/usr/bin/env python3
"""
Exp 3A Local Runner (Apple M4 MPS / CUDA):
Runs official Qwen/Qwen3-VL-Reranker-2B (Pass 2A pointwise yes/no linear scoring)
on the EXACT same 100 hard routed queries exported by Kaggle Exp 2A (exp3_routed_cases.json).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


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


def resolve_img(rel: str, lookup: dict[str, Path]) -> Path:
    parts = rel.replace("\\", "/").split("/")
    stem = Path(parts[-1]).stem
    if len(parts) >= 2 and f"{parts[-2]}/{stem}" in lookup:
        return lookup[f"{parts[-2]}/{stem}"]
    return lookup[stem]


def resize_for_qwen3(im: Image.Image, max_side: int = 384) -> Image.Image:
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    nw = max(64, int(round(w * scale / 32.0)) * 32)
    nh = max(64, int(round(h * scale / 32.0)) * 32)
    return im.resize((nw, nh))


def main() -> None:
    cases_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/kaggle_offline_exp2_exp3/results/exp3_routed_cases.json")
    img_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/audit/imgs_0_extracted")
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("runs/exp3a_reranker_2b/report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cases = json.loads(cases_path.read_text())
    lookup = build_image_lookup(img_dir)
    print(f"[EXP3A] Loaded {len(cases)} routed cases, {len(lookup)} indexed images", flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float16 if device.type in ("mps", "cuda") else torch.float32
    reranker_id = "Qwen/Qwen3-VL-Reranker-2B"

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(reranker_id, padding_side="left")
    lm = Qwen3VLForConditionalGeneration.from_pretrained(reranker_id, dtype=dtype).to(device).eval()

    tok_yes = processor.tokenizer.get_vocab()["yes"]
    tok_no = processor.tokenizer.get_vocab()["no"]
    w_diff = (lm.lm_head.weight.data[tok_yes] - lm.lm_head.weight.data[tok_no]).float().to(device)
    backbone = lm.model
    del lm.lm_head
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"[EXP3A] Loaded {reranker_id} on {device} ({dtype}) in {time.time()-t0:.1f}s", flush=True)

    instruct = (
        "Retrieve the pedestrian image that accurately matches the query's "
        "person appearance, scene, and specific normal or anomalous action."
    )

    latencies = []
    logits_all = []
    scores_all = []
    nan_count = 0

    for ci, case in enumerate(cases):
        q_text = case["caption"]
        q_logits = []
        q_scores = []
        for rel in case["cand_image_rels"]:
            im = resize_for_qwen3(Image.open(resolve_img(rel, lookup)).convert("RGB"), max_side=384)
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
                        {"type": "image", "image": im},
                    ],
                },
            ]
            inputs = processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(device)

            ts = time.time()
            with torch.no_grad():
                h = backbone(**inputs).last_hidden_state[:, -1].float()
                logit = float((h @ w_diff).item())
            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.time() - ts) * 1000.0)
            if not np.isfinite(logit):
                nan_count += 1
                logit = 0.0
            q_logits.append(logit)
            q_scores.append(float(1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))))

        logits_all.append(q_logits)
        scores_all.append(q_scores)
        if (ci + 1) % 10 == 0:
            print(f"[EXP3A] Scored {ci+1}/{len(cases)} queries ({np.mean(latencies):.1f} ms/pass)", flush=True)

    def eval_ranking(scores_list: list[list[float]], subset_mask: list[bool] | None = None) -> dict:
        r1 = 0
        mrr = 0.0
        n = 0
        for idx, (case, sc) in enumerate(zip(cases, scores_list)):
            if subset_mask is not None and not subset_mask[idx]:
                continue
            gt_pos = case["cand_indices"].index(case["gt_gallery_idx"])
            order = np.argsort(-np.array(sc))
            rk = int(np.where(order == gt_pos)[0][0]) + 1
            r1 += int(rk == 1)
            mrr += 1.0 / rk
            n += 1
        return {"n": n, "R@1": round(100.0 * r1 / max(n, 1), 2), "mAP_within_top12": round(100.0 * mrr / max(n, 1), 2)}

    s1_scores = [c["cand_scores_stage1"] for c in cases]
    missed_mask = [c["gt_rank_stage1"] > 1 for c in cases]
    hit_mask = [c["gt_rank_stage1"] == 1 for c in cases]

    # Sweep blend weights (w_s1, w_2a)
    blend_sweep = {}
    best_blend = None
    best_r1 = -1.0
    for w2 in [0.50, 0.65, 0.80, 1.0]:
        bl = []
        for s1, s2 in zip(s1_scores, logits_all):
            a1 = (np.array(s1) - np.mean(s1)) / (np.std(s1) + 1e-6)
            a2 = (np.array(s2) - np.mean(s2)) / (np.std(s2) + 1e-6)
            bl.append(((1.0 - w2) * a1 + w2 * a2).tolist())
        m = eval_ranking(bl)
        blend_sweep[f"w2a_{w2:.2f}"] = m
        if m["R@1"] > best_r1:
            best_r1 = m["R@1"]
            best_blend = (w2, bl)

    # Fixes vs regressions for Reranker-only and best blend
    def fixes_regr(scores_list):
        fixes, regr = 0, 0
        for case, sc in zip(cases, scores_list):
            gt_pos = case["cand_indices"].index(case["gt_gallery_idx"])
            was_ok = case["gt_rank_stage1"] == 1
            now_ok = int(np.argmax(sc)) == gt_pos
            if (not was_ok) and now_ok:
                fixes += 1
            if was_ok and (not now_ok):
                regr += 1
        return {"fixes": fixes, "regressions": regr, "net_gain_queries": fixes - regr}

    res = {
        "model": reranker_id,
        "device": str(device),
        "dtype": str(dtype),
        "n_routed_queries": len(cases),
        "mean_ms_per_pass_local": round(float(np.mean(latencies)), 1),
        "nan_count": nan_count,
        "stage1_baseline_on_routed": {
            "all": eval_ranking(s1_scores),
            "stage1_missed_slice": eval_ranking(s1_scores, missed_mask),
            "stage1_hit_slice": eval_ranking(s1_scores, hit_mask),
        },
        "reranker_2b_only": {
            "all": eval_ranking(logits_all),
            "stage1_missed_slice": eval_ranking(logits_all, missed_mask),
            "stage1_hit_slice": eval_ranking(logits_all, hit_mask),
            **fixes_regr(logits_all),
        },
        "blend_sweep": blend_sweep,
        "best_blend": {
            "w_2a": best_blend[0],
            "all": eval_ranking(best_blend[1]),
            "stage1_missed_slice": eval_ranking(best_blend[1], missed_mask),
            "stage1_hit_slice": eval_ranking(best_blend[1], hit_mask),
            **fixes_regr(best_blend[1]),
        },
        "per_query_logits": logits_all,
    }
    out_path.write_text(json.dumps(res, indent=2))
    print("[EXP3A SUMMARY]", json.dumps({k: v for k, v in res.items() if k != "per_query_logits"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
