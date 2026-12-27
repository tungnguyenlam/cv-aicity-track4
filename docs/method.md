# Method: text-to-image person retrieval, Sim2Real (AI City 2026 Track 4)

This page describes the current pipeline, the evidence for each stage and what we tried that did not help. Detailed logs
are in `WORKLOG.md` (read the newest entries with `grep -n '^## ' WORKLOG.md | tail -20`); reports are in `results/`.

**Current best on the PAB2026 server: `M5zoom_claims`, mAP 96.74 / R@1 94.59 / R@5 99.19 / R@10 99.49.** It is M5 (below)
plus two zero-shot additions: upscaled-image views and per-statement verification. The M4 sections further down describe the
earlier pipeline (best 93.80), which M5 builds on.

## Current pipeline: M5 + zoom + claims

```
query ──► M2 (SigLIP2 + WiSE-Ortho-DoRA) and Qwen3-VL-Embedding-8B (zero-shot), fused 0.6 / 0.4 ──► top-50
                                                                   │
          Qwen3-VL-Reranker-8B scores the top-50 (768 px); the 2B reranker rescores the top-10
                                                                   │
          zoom: the top-10 scored again on the upscaled image (small images enlarged to 768 px) by the 8B and the 2B
                                                                   │
          claims: the query is split into checkable statements (Qwen3-8B); the 8B scores each on the top-5;
                  statements are weighted by how much they separate the 5 candidates
                                                                   │
          all scores z-scored per query and added; image prices + CH-SIA make the answers one-to-one
```

| Step | Server mAP | R@1 | R@5 | R@10 | Code |
|---|---|---|---|---|---|
| M5: hybrid pool, 8B + 2B rerankers, prices + CH-SIA | 96.17 | 93.88 | 98.89 | 99.44 | `scripts/m5_gpu.py`, `scripts/eval_m5.py`, `src/rerank/m5.py` |
| M6: second look at unsure queries (not used) | 96.02 | 93.23 | 99.39 | 99.49 | `scripts/second_look.py` |
| M5 + zoom (upscaled 8B and 2B views on the top-10) | 96.54 | 94.24 | 99.14 | 99.49 | `scripts/local_m5_zoom.sh` |
| **M5 + zoom + claims** | **96.74** | **94.59** | **99.19** | **99.49** | `scripts/claim_verify.py`, `scripts/local_m5_claims.sh` |

- **Zoom** (weights picked on sibling-free ucc half A): ucc-1f half B +0.48 [-0.05, +1.09]; holdout of 764 unused ucc
  videos +0.56 [+0.07, +1.12]; rank-1 changes vs M5: 2.5 % on ucc, 3.1 % on PAB2026.
- **Claims** came from an error analysis of M5_zoom: of 87 remaining rank-1 errors on ucc, 58 have the GT in the
  top-5, and in 45 % the wrong pick differs from the query in one colour / clothing attribute. Offline the
  statement score did not help (ucc-1f half B -0.07, holdout -0.33 [-0.65, -0.07]); the server still gave +0.20
  (21 rank-1 changes). For changes this small, ucc did not predict the server's sign.
- Both additions are inference only (no training). Reproduce on one 48 GB GPU: `R=<run dir> bash scripts/local_m5_zoom.sh`
  (~6 h on an A40), then `scripts/local_m5_claims.sh` (~2.5 h).
- Dev protocol for M5 and later: **ucc-1f** (one frame per video, so no sibling frames, closer to PAB2026), choices
  on half A of the videos, half B reported with a video-level bootstrap CI, then the frozen choice is checked once on
  the holdout `ucc@h`. Before submitting, the share of rank-1 changes on PAB2026 is compared with ucc's (M6 changed
  2-3x more on PAB2026 than on ucc and lost on the server).

## Earlier pipeline (M1-M4)

### Pipeline at a glance

```
query caption ──► Stage 1: SigLIP2 + WiSE-Ortho-DoRA (M2) ──► top-50 of 36,773 gallery images
                                                                   │
                  Stage 2: Qwen3-VL-Reranker-2B (zero-shot) scores each (caption, image) pair
                           plain view (768 px, downsize only) + upscaled view for the top-10
                                                                   │
                  M3 fusion: w * z(reranker logit) + (1 - w) * z(Stage-1 score), per query
                                                                   │
                  M4: CH-SIA soft one-to-one assignment of each query's rank-1 across all queries
                                                                   ▼
                                                            top-10 per query
```

| Step | What changes | Server mAP | R@1 | R@5 |
|---|---|---|---|---|
| B0 | SigLIP2 zero-shot | 42.38 | 30.84 | 57.79 |
| M1 | + vanilla DoRA fine-tuning on the synthetic train set | 76.69 | 65.72 | 90.85 |
| M2 | WiSE-Ortho-DoRA (appearance / action heads + counterfactual loss) | 78.08 | 67.34 | 91.35 |
| M3 K20 | + zero-shot reranker on the M2 top-20, 768 px | 91.02 | 86.35 | 96.41 |
| M4 K20 | + CH-SIA assignment | 92.60 | 89.33 | 96.51 |
| M4 K50 | rerank the top-50 instead of the top-20 | 93.01 | 89.48 | 97.37 |
| **M4 zoom K50** | **+ upscaled second view for the top-10** | **93.80** | **90.85** | **97.32** |

## Stage 1: M2, SigLIP2 + WiSE-Ortho-DoRA

- Backbone `google/siglip2-so400m-patch14-384` with DoRA adapters and separate appearance / action heads, trained on the PAB2026 synthetic
  core-set (200k pairs) with mined counterfactual twins (same scene, different action) as hard negatives. WiSE
  interpolation with the frozen model is kept at beta 1.0 (pure fine-tuned); lower beta only diluted the gain.
- Inference: lowercased captions, long captions scored by sentence windows (`sentence_window_score_mean_max`).
- Code: `scripts/predict_pab2026.py` (writes `cands_pab2026.json`, the M2 top-K per query), `scripts/dump_stage1_cands.py`
  (labeled dev sets). Checkpoint: `m2/` in the public HF repo `tungnguyenlam/cvaicity-models`.
- Design and ablations: `docs/proposal_ortho_cas.md`, `docs/implementation_plan.md`.

## Stage 2: zero-shot reranker with an upscaled second view

- `Qwen/Qwen3-VL-Reranker-2B` with its official yes / no prompt; the score is the yes-minus-no logit. Every query's
  M2 top-50 is scored (no routing). Code: `scripts/rerank_stage2.py`, `src/rerank/qwen_reranker.py`.
- **Upscaled view (our addition, `scripts/person_zoom.py`).** The reranker's resize only downsizes. PAB2026 images are
  small (sample of 200: median 304 x 214 px), so about half of the gallery reaches the model at ~70 visual tokens
  even at 768 px. Each top-10 candidate is scored a second time on the whole image upscaled to 768 px (bicubic), and the
  two logits are averaged: `logit = 0.5 * plain + 0.5 * upscaled`.
  - ucc dev, M4 K50, half B: 81.97 -> 83.73 (+1.76, 95% CI [+0.50, +2.97]); video level +0.42 [-0.24, +1.12].
    Server: 93.01 -> 93.80 (+0.79).
  - A crop around the detected people (Faster R-CNN, +15 % margin) instead of the whole image did not help
    (+0.57 [-0.61, +1.66]); with more weight on the crop it lost 2-10 points. Losing the scene context costs more than
    the zoom gains. Report: `results/person_zoom_ucc_2026-12-26.md`.

## M3 fusion and M4 assignment (CH-SIA)

- **M3**: per query, `w * z(logit) + (1 - w) * z(s1)` over the reranked top-K (z-scored within the query), then the
  rest of the M2 list unchanged. Code: `src/rerank/sweep.py`, `src/assignment/m4.py::m3_head`.
- **M4**: in PAB2026 each gallery image is the answer of at most one query, but independent ranking gives many
  queries the same rank-1. CH-SIA (entropy-weighted, confidence-hierarchical, soft-injective assignment) picks one
  image per query from its top `k_assign` under a soft one-to-one constraint; the pick moves to rank 1 and the rest
  keeps the M3 order. Code: `src/assignment/chsia.py`, `src/assignment/m4.py`, export with `scripts/eval_assign.py export`.
- Settings: K 50, `w` 0.8 (picked on ucc half A; 0.7 before the upscaled view), `k_assign` 10, assignment on the fused
  score, temp 0.3, slack 3.0. Ablation: the gain comes from the injectivity, entropy weighting adds +0.06 to +0.22.

## How we evaluate before submitting

- **Dev set**: PAB2025 `ucc` (real CCTV), first 1,500 queries, 5,320 images (gated copy in `hieuclc/public`).
  Not used for training. PAB2026 test labels are never used.
- **Selection protocol** (used for every step since the reranker SFT): queries split into two halves (`split_halves`, seed 0). Every hyperparameter is picked
  on half A; half B is reported with a paired bootstrap 95 % CI (2,000 resamples) against the current pipeline.
  A new step is submitted only if its half-B CI is above 0.
- **Known bias**: ucc has 5 frames per video, and 72 % of its images have a near-duplicate sibling frame (thumbnail
  cosine > 0.95), versus 1.6 % in PAB2026. A large part of the ucc errors is picking the sibling frame, which barely
  exists on the server. We therefore also report a video-level (sibling-free) mAP and treat it as the lower
  estimate. So far the server gain has fallen between the video-level and frame-level ucc gains.
  Report: `results/ucc_error_analysis_2026-12-26.md`.
- Submissions are made by hand (quota), one file per submission, with `scripts/submit_eval.py` (credentials from
  Colab secrets or a local env file, never in the repo).

## Tried, did not help

| Direction | Result | Where |
|---|---|---|
| Reranker LoRA SFT on the synthetic train set | ucc +2.6, but server -1 at K20 and K50 (92.08 vs 93.01) | WORKLOG 2026-12-24/25, `docs/reranker_training.md` |
| Aspect-split and listwise reranking prompts | no gain on ucc | WORKLOG 2026-12-23 |
| Caption bridge: VLM captions of the gallery + text-text similarity fused into Stage 1 | Stage 1 +3.6 mAP on ucc, only +0.2 [-0.7, +1.2] after rerank + CH-SIA | `results/caption_bridge_fusion_ucc_2026-12-26.md` |
| Person crop as the second view | see Stage 2 | `results/person_zoom_ucc_2026-12-26.md` |
| Ops-ColQwen3-4B multi-vector rescoring of the M2 top-N | parked as a baseline, not run | `scripts/stage1_colqwen.py` |
| M6: second look at the 40 % least sure M5 queries (8B on enlarged images + caption likelihood), 2B pass removed | ucc +1.4, server 96.02 vs 96.17 | WORKLOG 2026-12-26 |
| M5 with images kept up to 1280 visual tokens | server 95.78 vs 96.17 | server list (`M5_keep1280`) |

Reading of these results: the captioner and the reranker share the Qwen3-VL backbone, so text derived from the image adds
little after the reranker; synthetic-data SFT moves the reranker away from the real domain.

## Confidence-routed deeper reranking (M4 era, superseded)

At 93.80 our R@5 was 97.3 vs ~99 for ranks 11-13, so a few % of queries had the GT outside the reranked top-50. A
label-free "unsure" score (low best reranker logit, AUROC 0.86; flat M2 scores, AUROC 0.86) picked the queries whose
ranks 51-100 were reranked (`scripts/deep_rerank.py`). Server: `M4_deep_K50` = 94.29 (+0.49 over M4 zoom). M5's hybrid
pool made it unnecessary: the GT is in its top-50 for 99.87 % of one-frame ucc queries.

## Reproducing M4 zoom (93.80)

For the current best use `scripts/local_m5_zoom.sh` and `scripts/local_m5_claims.sh` (see the top of this page).
The Colab notebooks live outside git (`notebooks/` is ignored because they contain Drive file ids). Ask a team member for
a copy. Run order on a Colab L4, each resumable from caches on Drive:

1. M2 candidates for PAB2026: `python scripts/predict_pab2026.py --checkpoint <m2 ckpt> --beta 1.0 --keep 50 --out-dir runs/sub_m2_b1`.
2. Plain reranker scores of the top-50 at 768 px: `scripts/rerank_stage2.py --top-k 50 --max-side 768`
   (notebook `pab2026_k50_parallel_colab.ipynb`, several processes on one GPU).
3. Upscaled view of the top-10 and blend: `scripts/person_zoom.py score --view full --top-k 10 --max-side 768`,
   then `person_zoom.py blend --lam 0.5` (notebook `person_zoom_colab.ipynb`).
4. Export: `scripts/eval_assign.py export --k 50 --w 0.8 --k-assign 10 --assign-score fused --temp 0.3 --slack 3.0`.
