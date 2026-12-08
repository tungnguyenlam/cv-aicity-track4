#!/usr/bin/env python3
"""
Exp 3 Full Local Runner (Apple M4 MPS / CUDA):
Evaluates BOTH Pass 2A and Pass 2B on the EXACT 100 hard routed queries from Exp 2A:
  - Pass 2A: Qwen/Qwen3-VL-Reranker-2B (official yes/no linear head on last_hidden_state[:, -1])
  - Pass 2B: Qwen/Qwen3-VL-2B-Instruct (single-token A/B side-by-side visual duel with position debiasing)
  - Full cascade comparison: Stage-1 -> Pass 2A -> Blend(S1+2A) -> Pass 2B Visual Duel on Top-2
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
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


def make_side_by_side(path_a: Path, path_b: Path, tile_size: int = 320) -> Image.Image:
    def prep(p: Path, label: str) -> Image.Image:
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


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def clear_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    cases_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/exp2_siglip2_audit/exp3_routed_cases.json")
    img_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/audit/imgs_0_extracted")
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("runs/exp3_qwen3_2b_audit/report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cases = json.loads(cases_path.read_text())
    lookup = build_image_lookup(img_dir)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("mps", "cuda") else torch.float32
    print(f"[EXP3] {len(cases)} routed queries | device={device} | dtype={dtype}", flush=True)

    # ---------------- PASS 2A: Qwen/Qwen3-VL-Reranker-2B ----------------
    reranker_id = "Qwen/Qwen3-VL-Reranker-2B"
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(reranker_id, padding_side="left", local_files_only=True)
    lm = Qwen3VLForConditionalGeneration.from_pretrained(reranker_id, dtype=dtype, local_files_only=True).to(device).eval()

    tok_yes = proc.tokenizer.get_vocab()["yes"]
    tok_no = proc.tokenizer.get_vocab()["no"]
    w_diff = (lm.lm_head.weight.data[tok_yes] - lm.lm_head.weight.data[tok_no]).float().to(device)
    backbone = lm.model
    del lm.lm_head
    clear_cache(device)
    print(f"[PASS2A] Loaded {reranker_id} in {time.time()-t0:.1f}s", flush=True)

    instruct = (
        "Retrieve the pedestrian image that accurately matches the query's "
        "person appearance, scene, and specific normal or anomalous action."
    )

    p2a_lat = []
    p2a_logits_all = []
    p2a_nan = 0
    for ci, case in enumerate(cases):
        q_logits = []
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
                        {"type": "text", "text": case["caption"]},
                        {"type": "text", "text": "\n<Document>:"},
                        {"type": "image", "image": im},
                    ],
                },
            ]
            inputs = proc.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(device)
            ts = time.time()
            with torch.no_grad():
                h = backbone(**inputs).last_hidden_state[:, -1].float()
                logit = float((h @ w_diff).item())
            sync(device)
            p2a_lat.append((time.time() - ts) * 1000.0)
            if not np.isfinite(logit):
                p2a_nan += 1
                logit = 0.0
            q_logits.append(logit)
        p2a_logits_all.append(q_logits)
        if (ci + 1) % 10 == 0:
            print(f"[PASS2A] {ci+1}/{len(cases)} queries ({np.mean(p2a_lat):.1f} ms/pass)", flush=True)

    del backbone, lm, proc, w_diff
    clear_cache(device)

    def eval_ranking(scores_list: list[list[float]], subset_mask: list[bool] | None = None) -> dict:
        r1 = r2 = 0
        mrr = 0.0
        n = 0
        for idx, (case, sc) in enumerate(zip(cases, scores_list)):
            if subset_mask is not None and not subset_mask[idx]:
                continue
            gt_pos = case["cand_indices"].index(case["gt_gallery_idx"])
            order = np.argsort(-np.array(sc))
            rk = int(np.where(order == gt_pos)[0][0]) + 1
            r1 += int(rk == 1)
            r2 += int(rk <= 2)
            mrr += 1.0 / rk
            n += 1
        return {
            "n": n,
            "R@1": round(100.0 * r1 / max(n, 1), 2),
            "R@2": round(100.0 * r2 / max(n, 1), 2),
            "mAP_within_top12": round(100.0 * mrr / max(n, 1), 2),
        }

    def fixes_regr(scores_list):
        fixes = regr = 0
        for case, sc in zip(cases, scores_list):
            gt_pos = case["cand_indices"].index(case["gt_gallery_idx"])
            was_ok = case["gt_rank_stage1"] == 1
            now_ok = int(np.argmax(sc)) == gt_pos
            fixes += int((not was_ok) and now_ok)
            regr += int(was_ok and (not now_ok))
        return {"fixes": fixes, "regressions": regr, "net_gain_queries": fixes - regr}

    s1_scores = [c["cand_scores_stage1"] for c in cases]
    missed_mask = [c["gt_rank_stage1"] > 1 for c in cases]
    hit_mask = [c["gt_rank_stage1"] == 1 for c in cases]
    trunc_mask = [c.get("gt_tok_len", 0) > 64 for c in cases]
    short_mask = [c.get("gt_tok_len", 0) <= 64 for c in cases]

    blend_sweep = {}
    best_w2, best_blend, best_r1 = 0.65, None, -1.0
    for w2 in [0.50, 0.65, 0.80, 1.00]:
        bl = []
        for s1, s2 in zip(s1_scores, p2a_logits_all):
            a1 = (np.array(s1) - np.mean(s1)) / (np.std(s1) + 1e-6)
            a2 = (np.array(s2) - np.mean(s2)) / (np.std(s2) + 1e-6)
            bl.append(((1.0 - w2) * a1 + w2 * a2).tolist())
        m = eval_ranking(bl)
        blend_sweep[f"w2a_{w2:.2f}"] = m
        if m["R@1"] > best_r1:
            best_r1 = m["R@1"]
            best_w2 = w2
            best_blend = bl

    # Save intermediate Pass 2A results before loading Pass 2B
    partial = {
        "pass2a_reranker_2b": {
            "model": reranker_id,
            "mean_ms_per_pass_m4_mps": round(float(np.mean(p2a_lat)), 1),
            "nan_count": p2a_nan,
            "stage1_baseline": {
                "all": eval_ranking(s1_scores),
                "missed_slice": eval_ranking(s1_scores, missed_mask),
                "hit_slice": eval_ranking(s1_scores, hit_mask),
                "truncated_gt64_slice": eval_ranking(s1_scores, trunc_mask),
                "short_le64_slice": eval_ranking(s1_scores, short_mask),
            },
            "reranker_only": {
                "all": eval_ranking(p2a_logits_all),
                "missed_slice": eval_ranking(p2a_logits_all, missed_mask),
                "hit_slice": eval_ranking(p2a_logits_all, hit_mask),
                "truncated_gt64_slice": eval_ranking(p2a_logits_all, trunc_mask),
                "short_le64_slice": eval_ranking(p2a_logits_all, short_mask),
                **fixes_regr(p2a_logits_all),
            },
            "blend_sweep": blend_sweep,
            "best_blend": {
                "w_2a": best_w2,
                "all": eval_ranking(best_blend),
                "missed_slice": eval_ranking(best_blend, missed_mask),
                "hit_slice": eval_ranking(best_blend, hit_mask),
                **fixes_regr(best_blend),
            },
        }
    }
    out_path.write_text(json.dumps(partial, indent=2))
    print("[PASS2A SUMMARY]", json.dumps(partial, indent=2), flush=True)

    # ---------------- PASS 2B: Single-Token Pairwise Visual Duel (Qwen3-VL-2B-Instruct) ----------------
    duel_id = "Qwen/Qwen3-VL-2B-Instruct"
    t1 = time.time()
    d_proc = AutoProcessor.from_pretrained(duel_id, local_files_only=True)
    d_model = Qwen3VLForConditionalGeneration.from_pretrained(duel_id, dtype=dtype, local_files_only=True).to(device).eval()
    tok_A = d_proc.tokenizer.encode("A", add_special_tokens=False)[0]
    tok_B = d_proc.tokenizer.encode("B", add_special_tokens=False)[0]
    print(f"[PASS2B] Loaded {duel_id} in {time.time()-t1:.1f}s (tok_A={tok_A}, tok_B={tok_B})", flush=True)

    duel_lat = []
    duel_nan = 0

    def duel_once(q_text: str, p_a: Path, p_b: Path) -> float:
        nonlocal duel_nan
        sbs = make_side_by_side(p_a, p_b, tile_size=320)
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
        inputs = d_proc.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(device)
        ts = time.time()
        with torch.no_grad():
            lg = d_model(**inputs).logits[0, -1].float()
            delta = float((lg[tok_A] - lg[tok_B]).item())
        sync(device)
        duel_lat.append((time.time() - ts) * 1000.0)
        if not np.isfinite(delta):
            duel_nan += 1
            return 0.0
        return delta

    def eval_duel_on(base_scores: list[list[float]], tag: str) -> dict:
        orders = [np.argsort(-np.array(sc)) for sc in base_scores]
        margins = [float(sc[o[0]] - sc[o[1]]) for sc, o in zip(base_scores, orders)]
        tie_thr = float(np.percentile(margins, 40))

        top2_has_gt = base_wins = d1_wins = ddeb_wins = 0
        final_all = final_ties = final_hybrid = 0

        for ci, (case, ord_i, mb) in enumerate(zip(cases, orders, margins)):
            c0, c1 = int(ord_i[0]), int(ord_i[1])
            gt_pos = case["cand_indices"].index(case["gt_gallery_idx"])
            p0 = resolve_img(case["cand_image_rels"][c0], lookup)
            p1 = resolve_img(case["cand_image_rels"][c1], lookup)
            d_ab = duel_once(case["caption"], p0, p1)
            d_ba = duel_once(case["caption"], p1, p0)
            d_deb = 0.5 * (d_ab - d_ba)

            w_1p = c0 if d_ab >= 0 else c1
            w_deb = c0 if d_deb >= 0 else c1
            # Soft hybrid: combine Pass-2A margin + duel delta (only flip if duel strongly disagrees)
            w_hyb = c1 if (mb <= tie_thr and d_deb < -0.5) else c0

            if gt_pos in (c0, c1):
                top2_has_gt += 1
                base_wins += int(c0 == gt_pos)
                d1_wins += int(w_1p == gt_pos)
                ddeb_wins += int(w_deb == gt_pos)
            final_all += int(w_deb == gt_pos)
            final_ties += int((w_deb if mb <= tie_thr else c0) == gt_pos)
            final_hybrid += int(w_hyb == gt_pos)
            if (ci + 1) % 25 == 0:
                print(f"[PASS2B-{tag}] {ci+1}/{len(cases)} pairs ({np.mean(duel_lat):.1f} ms/pass)", flush=True)

        return {
            "top2_pairs_containing_gt": top2_has_gt,
            "base_acc_on_top2_with_gt": round(100.0 * base_wins / max(top2_has_gt, 1), 2),
            "duel_1pass_acc_on_top2_with_gt": round(100.0 * d1_wins / max(top2_has_gt, 1), 2),
            "duel_debiased_2pass_acc_on_top2_with_gt": round(100.0 * ddeb_wins / max(top2_has_gt, 1), 2),
            "final_r1_if_duel_all_top2": round(100.0 * final_all / len(cases), 2),
            "final_r1_if_duel_bottom40pct_ties": round(100.0 * final_ties / len(cases), 2),
            "final_r1_if_hybrid_confident_flip": round(100.0 * final_hybrid / len(cases), 2),
            "tie_margin_threshold": round(tie_thr, 4),
        }

    duel_on_reranker = eval_duel_on(p2a_logits_all, "RerankerTop2")
    duel_on_blend = eval_duel_on(best_blend, "BlendTop2")

    del d_model, d_proc
    clear_cache(device)

    full = {
        "device": str(device),
        "dtype": str(dtype),
        "n_routed_queries": len(cases),
        **partial,
        "pass2b_pairwise_visual_duel": {
            "model": duel_id,
            "mean_ms_per_single_forward_pass_m4_mps": round(float(np.mean(duel_lat)), 1),
            "nan_count": duel_nan,
            "on_reranker_2b_top2": duel_on_reranker,
            "on_best_blend_top2": duel_on_blend,
        },
    }
    out_path.write_text(json.dumps(full, indent=2))
    print("[EXP3 COMPLETE]", json.dumps(full, indent=2), flush=True)


if __name__ == "__main__":
    main()
