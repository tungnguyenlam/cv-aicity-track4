# Worklog

## 2026-12-07 - Repo worklog rule, CLAUDE.md symlink, and Kaggle GPU setup
- Added `## Worklog` rule to `AGENTS.md` (adapted metrics to mAP/R@1/VRAM/latency) and symlinked `CLAUDE.md -> AGENTS.md`.
- Repaired local Kaggle CLI via `uv tool install --force --with six kaggle` (`kaggle==2.2.5`); verified auth (`tungnguyenlam`, `~/.kaggle/access_token`).
- Audited Google Drive Track 4 dataset IDs (75 `train_webp` shards, `annotation/train`, `name-masked_test-set`) and confirmed Dual-T4 batch dispatch works via `kaggle-dispatch`.

## 2026-12-07 - Exp 1: PAB metadata, redundancy & truncation audit (3 shards + real test)
- Run: `exp1_metadata_audit` (`scripts/exp1_metadata_audit.py`), full report in `runs/exp1_metadata_audit/report.json`.
- Scope: 3 train JSONL shards (`imgs_0..2`, 40,728 rows; projected 1,018,200 rows across 75 shards) + 1,978 real test queries (`query_text.json`).
- Key findings:
  - **64-token truncation trap:** Train captions avg 50.3 words (~42.19% est. >64 tok); test queries avg 47.7 words (~35.49% est. >64 tok). Rules in truncation-aware routing / chunked text encoding for SigLIP2 + Stage-2 VLM reranking.
  - **No pre-packaged `hard_i`/`hard_c` columns:** JSONL has only `{image, caption, image_id, scene, normal|anomaly}` (`goal` 37.14%, `full` 34.40%, `wentwrong` 28.46%). Intra-shard `goal/{n}` vs `full/{n}` same-scene rate is only 3.71%. Rules out index-paired counterfactuals; rules in embedding-mined same-appearance/different-action counterfactuals.
  - **Head skew & diffusion redundancy:** `"falling"` = 10,083/40,728 rows (24.8% total, 39.4% anomalies); 4,760 unique action strings (2,558 singletons). Only 16,620 unique `(subdir, idx)` prompt slots across 3 shards (~50-61x re-generations across 75 shards). Strongly validates Action-Stratified Core-Set Curation.
  - **Real test linguistic rewrites:** 11 perturbation styles in `change` (`all`: 498, `word2`: 267, `word`: 257, `order`: 250, `order2`: 236, etc.).
- Dispatched Exp 1B (10 shards + exact SigLIP2 tokenizer) + Exp 2A/2B + Exp 3 to Kaggle Dual-T4 (`tungnguyenlam/ortho-cas-exp2-exp3-audit`).

## 2026-12-07 - Kaggle GPU block & local Apple M4 MPS pivot

- **Decision:** Pivot Exp 1B, Exp 2A, and Exp 3 execution from Kaggle Dual-T4 to local Apple M4 (`mps`, `bfloat16`); defer Exp 2B (full 36,773 real test gallery encoding) until GPU access is restored.
- **Root cause:** Kaggle kernels (`tungnguyenlam/ortho-cas-exp2-exp3-audit`, `ortho-cas-t4-hw-bench`) failed with outbound internet disabled (`ExtServers: [192.0.2.1]`) and `"gpus": []` even with `enable_gpu: true` + `NvidiaTeslaT4` (account likely needs phone verification), plus intermittent `api.kaggle.com` timeouts.
- **Hardware constraint:** Local M4 MPS encodes `siglip2-so400m-patch14-384` at `3.1 img/s` (`~3.3 h` for 36,773 test images), so full real-test gallery encoding is skipped locally.
- **Data/models cached locally:** `imgs_0..9.json`, `imgs_0.zip` (`data/audit/imgs_0_extracted`), `gallery.zip`, `google/siglip2-so400m-patch14-384`, `Qwen/Qwen3-VL-Reranker-2B`, `Qwen/Qwen3-VL-2B-Instruct`.

## 2026-12-07 - Exp 1B: 10-shard PAB metadata & exact SigLIP2 tokenizer audit

- **Run:** `scripts/local_mps_exp1b_exp2a.py` (`run_exp1b`) -> `runs/exp2_siglip2_audit/exp1b_report.json`.
- **Scale & redundancy (10 shards):** `135,490` rows (`avg 13,549/shard`, projected `1,016,175` across 75 shards); split `goal=50,341 / wentwrong=38,558 / full=46,591`; `18,295` unique prompt slots (`7.41` gens/slot in 10 shards, projected `55.5` gens/slot in 75 shards); `8,270` unique actions, `1,512` scenes, `24,288` action×scene strata.
- **Class skew:** `Falling` = `24.72%` of all rows and `39.34%` of anomaly rows -> mandates action×scene stratified sampling + `Falling` cap.
- **Counterfactual structure:** `34,812` `goal`↔`full` shared-idx pairs have `99.89%` different action but only `3.69%` same scene -> rules out filename-ID pairing as counterfactual mining; must mine counterfactuals via visual embeddings.
- **Exact SigLIP2 tokenization (`max_len=64`):** Train `33.38%` >64 tok (`13.06%` >77, mean `59.2`, p90 `81`, max `133`); Test (`n=1,978`) `31.95%` >64 tok (`11.27%` >77, mean `58.86`, p90 `79`, max `127`) -> rules out single-pass 64-tok text encoding without multi-chunk/head-tail fusion or long-context Stage-2.

## 2026-12-07 - Exp 2A: Zero-shot SigLIP2-SO400M-384 audit (3k imgs_0 gallery, 1k queries)

- **Run:** `scripts/local_mps_exp1b_exp2a.py` (`mps`) -> `runs/exp2_siglip2_audit/exp2a_report.json`, `runs/exp2_siglip2_audit/exp3_routed_cases.json`.
- **Throughput:** `3.1 img/s` (`957.1 s` for 3k gallery), `18.18 s` for 1k queries, `8.6 ms` matmul search.
- **Overall metrics (`n=1,000`):** `R@1=77.6%`, `R@5=94.8%`, `R@10=97.5%`, `R@12=98.5%`, `R@50=99.7%`, `mAP_MRR=85.14%` (normal `78.4%` vs anomaly `76.8%`).
- **64-tok truncation impact:** `short (<=64, n=672)` `R@1=81.70%` / `mAP=87.85%` vs `truncated (>64, n=328)` `R@1=69.21%` / `mAP=79.59%` (**-12.49 pp R@1**), while `R@12` stays `98.48%` -> proves Stage-1 retrieves GT into Top-12 even when truncated.
- **Failure taxonomy (224 R@1 misses):** `93.3%` (`209/224`) recoverable in Top-12; `82.59%` wrong action, `50.89%` normal↔anomaly flip, `62.05%` high visual sim `>=0.70` with wrong action, `37.95%` same scene + diff action.
- **Margin routing calibration:** `p60-p100` already hit `99.0–99.5%` R@1; routing `bottom_35%` (`m<=0.01799`) captures `81.7%` of all R@1 errors (`bottom_40%`: `86.16%`, `bottom_50%`: `94.2%`).
- **Embedding counterfactual mining (`imgs_0`):** `86.23%` (`2,587/3,000`) images have a diff-action visual NN with cosine sim `>=0.75` (mean `0.8199`, p90 `0.8985`, `38.9%` same scene) -> validates visual-embedding counterfactual mining.

## 2026-12-07 - Exp 3: Stage-2 Qwen3-VL-Reranker-2B vs Pass 2B Visual Duel (60 routed queries)

- **Run:** `scripts/local_mps_exp3_duel.py` (`mps`, `bfloat16`, Top-10 candidates from Exp 2A) -> `runs/exp3_qwen3_2b_audit/report.json`.
- **Pass 2A (`Qwen/Qwen3-VL-Reranker-2B`, `739.9 ms/pass`, `0 NaN`):** Boosts Stage-1 `R@1: 30.0% -> 100.0%` (`mAP: 56.31% -> 100.0%`, `42 fixes`, `0 regressions`); completely erases truncation penalty (`34.48% -> 100.0%`, `n=29`). Blend sweep prefers pure Reranker (`w2a=1.00`: `100.0%` vs `0.80`: `98.33%`, `0.65`: `93.33%`, `0.50`: `90.0%`).
- **Pass 2B (`Qwen/Qwen3-VL-2B-Instruct` side-by-side duel on Top-2, `1017.0 ms/pass`, `0 NaN`):** On Reranker-2B Top-2 (`100.0%` base), unconditional 2-pass debiased duel regresses to `93.33%` (`1-pass`: `98.33%`, `bottom40% ties`: `96.67%`, `hybrid confident flip`: `98.33%`).
- **Caveat & decision:** `100.0%` is a synthetic 3k-gallery proxy upper bound (1-to-1 exact captions, no real CCTV domain shift), not expected verbatim on 36.7k real PAB. Still, it **rules in** `Qwen3-VL-Reranker-2B` as primary Stage-2 and **rules out** unconditional Pass 2B Visual Duel (adds ~2s/query + regressions); simplify proposal Stage-2 to uncertainty-routed `Qwen3-VL-Reranker-2B` (or gate Pass 2B strictly on low Reranker margin).

## 2026-12-07 - Exp 2C: Zero-training Stage-1 long-query fusion & Action×Scene core-set curve

- **Run:** `scripts/local_lowram_exp2c_text_and_coreset.py` (local M4 MPS text-only `bs=16`, peak footprint `2.75 GB`, `0 swaps`, reusing `imgs0_3k_siglip2_embs.npy`) -> `runs/exp2_siglip2_audit/exp2c_text_fusion_and_coreset.json`.
- **Stage-1 long-query ablation (`n=1,000`, `328` truncated `>64 tok`):**
  - `baseline_64`: Overall `R@1=77.60% / R@12=98.50% / mAP=85.14%`; Trunc `>64`: `R@1=69.21% / R@12=98.48% / mAP=79.59%`.
  - **Rules out naive `two_chunk_50_50` (`[0:64]+[64:128]`):** regresses Trunc `>64` to `R@1=64.02%` (**-5.19 pp**, Overall `75.90%`) because short noisy tail stubs dilute the head.
  - **Rules in `sentence_window_score_mean_max` (`0.7*mean + 0.3*max` over `<=64`-tok sentence windows):** boosts Trunc `>64` to `R@1=73.48%` (**+4.27 pp**), `R@12=99.09%` (**+0.61 pp**), `mAP=82.51%` (**+2.92 pp**); Overall `R@1=79.00%` (**+1.40 pp**), `R@12=98.70%`, `mAP=86.10%` at zero training cost.
  - Runner-up (single-vector, zero extra matmul): `sliding_head_tail_75_25` (`0.75*[0:64] + 0.25*[last 64]`) lifts Trunc `>64` to `R@1=73.17%` (**+3.96 pp**), Overall `R@1=78.90%` (**+1.30 pp**).
- **Real-test `change` × truncation (`n=1,978`):** `narrative` `69.12%` `>64 tok` (`p90=118`), `formal` `63.64%`, `spoken` `52.87%`, `word` `44.75%`; `order`+`order2` = `24.57%` (`486` queries, `28.8–31.6%` truncated).
- **Core-set curve (10-shard `135,490` -> 75-shard projection):** `200k` budget (`80.32%` reduction from `1.016M`) retains **100.0%** unique actions (`8,270`) and **100.0%** unique `(action, scene)` strata (`24,288`), cutting `Falling` from `24.72%` to `2.37%` (`150k` / `85.24%` reduction retains `99.46%` actions, `82.35%` strata).

## 2026-12-07 - Exp 2B: Real PAB2026 test-set audit on Colab Free T4 (36,773 gallery / 1,978 queries)

- **Run:** `scripts/colab_exp2b_real_test.py` via Hydrogen on Colab Free `Tesla T4` (`--auth adc`, `torch.float16`, `0 NaN`, session stopped cleanly) -> `runs/exp2_siglip2_audit/exp2b_real_test_report.json`, `real_gallery_siglip2_embs.npy` (`84.72 MB`), `real_test_top12_candidates.json`.
- **Throughput & latency:** `36,773` images encoded in `2112.7 s` (`17.4 img/s`, **5.6× faster** than M4 MPS `3.1 img/s`); full `1,978 × 36,773` matmul search `1.57–1.96 s` (`<1.0 ms/query`).
- **Real-domain margin collapse (`standard_64tok`):** `p10=0.00099 / p25=0.00273 / p35=0.00409 / p50=0.00653 / p75=0.01321 / p90=0.02366` — **4.6× tighter** than synthetic 3k `Exp 2A` (`p50~0.030`) -> **rules out fixed synthetic margin thresholds**; mandates **batch-quantile uncertainty routing**.
- **Severe real-test hubness/collisions (`standard_64tok`):** only `1,640` unique Top-1 images across `1,978` queries; **597 queries (`30.18%`)** collide on identical Top-1, **951 (`48.08%`)** have Top-1 inside another query's Top-2 -> motivates Stage-1 Dual-Softmax/QB-Norm hubness suppression + Stage-2 VLM reranking.
- **Long-query real-test shift (`632` queries `>64 tok` = `31.95%`):**
  - `two_chunk_128tok` (50/50) shrinks margin across all quantiles (`p50: 0.00653 -> 0.00601`) and flips `66.3%` (`419/632`) Top-1 -> corroborates Exp 2C dilution regression.
  - `sliding_head_tail_64` (60/40) widens margin across all quantiles (`p50: 0.00653 -> 0.00677`, `p90: 0.02366 -> 0.02441`) and flips `41.46%` (`262/632`) Top-1.

## 2026-12-07 - Drafted 2-page ORTHO-CAS proposal & Vietnamese concept guide
- Authored submission-ready 2-page English proposal (`docs/proposal_ortho_cas.md`) incorporating all verified Exp 1–3 audit refinements (Action×Scene 150k–200k core-set, visual embedding-mined counterfactuals, `sentence_window_score_mean_max` / `sliding_head_tail` long-query fusion, Stage-1 QB-Norm/Dual-Softmax hubness suppression, batch-quantile routing for 4.6× real margin collapse, `Qwen3-VL-Reranker-2B` primary Stage-2 with unconditional Pass 2B dropped, and dual-protocol `CH-SIA` evaluation).
- Authored comprehensive Vietnamese concept/keyword walkthrough and defense Q&A (`docs/proposal_guide_vi.md`).

## 2026-12-07 - Exp 2D (Hubness + CH-SIA) & Detailed Implementation Plan
- **Run:** `scripts/local_exp2d_hubness_and_chsia.py` (local M4 MPS text-only, `169s`) -> `runs/exp2_siglip2_audit/exp2d_hubness_and_chsia.json`.
- **Synthetic 3k (labeled, zero-training):** `B0` `R@1=77.60% / mAP=85.14%` -> `B1` `79.00% / 86.10%` -> **Streaming `B1+QB_CSLS(k=10,a=0.5)`** `R@1=86.80% (+7.80 pp) / mAP=91.79% (+5.69 pp)` (coll `16.4% -> 8.5%`) -> **Batch `B1+DSL(t=0.02)`** `88.60% / 92.83%` (coll `2.2%`) -> **`B1+QB_CSLS+CH-SIA`** `89.00% / 92.95%` (`64 ms` CPU, `0%` coll).
- **Real PAB2026 (36,773 × 1,978):** `B1_sent_window` raises collisions `30.18% -> 34.83%`; streaming `QB_CSLS(a=0.5)` cuts collisions to `23.46%` (`38.0%` Top-1 flip); batch `DSL(t=0.02)` cuts to `9.45%` (`58.3%` flip); `CH-SIA` solves 100% unique Top-1 in `1.18–1.29 s` CPU. High real flip rate mandates sweeping `alpha`/`t` on labeled `PAB2025` + `PAB2026` eval server.
- **Decision & Plan:** Authored `docs/implementation_plan.md` targeting Colab Pro L4 (24 GB) / A100 (40 GB) (`599.23` CU verified via `colab usage`) + HF Hub mirroring + 3-tier eval (`val_syn_18x`, `PAB2025` real GT, `PAB2026` eval server) + `src/` architecture and Phase 0–5 go/no-go gates. Delegated Phase 0A (eval harness + `B0` submission) and Phase 0C (Colab L4 VRAM + real-test reranker check) to Gemini 4 Hydrogen (High).

## 2026-12-07 - Phase 0A complete: Eval harness, repo fixes & B0 submission verified
- Fixed mistaken `README.md` citation (`2412.00692` -> `2411.17776`) and updated `requirements.txt` with full training/reranking dependencies.
- Verified AI City 2026 Track 4 `answer.txt` schema against `aiclub-uit/aicity2026-track4`: `1,978` lines matching `query_index.txt`, `10` space-separated bare gallery stems/line (no `gallery/` or `.jpg`), packed at root of `answer.zip`.
- Implemented `src/eval/metrics.py` (single + multi-positive mAP/R@k/collision/margins) and `src/eval/submission.py` + `tests/test_eval.py` (`5 passed`).
- Generated & validated `runs/b0_frozen_siglip2/answer.zip` (`1,978/1,978` lines, `0` errors, ready for eval server smoke-test) and recorded PAB2025 OneDrive/Baidu download links from `Shuyu-XJTU/CMP`.

## 2026-12-07 - Phase 0C script ready; Colab Pro L4/A100/G4 transient 503
- Implemented and locally syntax/selection-verified `scripts/colab_l4_preflight_check.py` (Part 1: `WiSE-Ortho-DoRA` BF16 5-step VRAM/throughput benchmark across `bs={16,32}` × `grad_ckpt={False,True}`; Part 2: `Qwen3-VL-Reranker-2B` BF16 over 30 hard real PAB2026 queries = 360 passes with selective `gallery.zip` extraction).
- **Operational block:** Colab Pro `L4`, `A100`, `G4` currently return `HTTP 503 Service Unavailable` on `/tun/m/assign` (`T4` and `CPU` provision immediately; `0` active sessions, `599.23` CU untouched). Retry `L4` once Colab capacity recovers.

## 2026-12-07 - Phase 1A complete: src/retrieval & src/assignment core modules
- Implemented `src/retrieval/` (`long_query.py`, `hubness.py`, `search.py`) and `src/assignment/` (`calibration.py` per-source `PlattCalibrator`, `chsia.py` entropy-weighted soft-injective `solve_chsia`).
- Verified `tests/test_retrieval_and_chsia.py` + `tests/test_eval.py`: `12 passed in 0.51s`.

## 2026-12-07 - Phase 1B complete: Core-set curation, zero-leakage val split & tar packer
- Implemented `src/data/coreset.py`, `src/data/pack_tar.py`, and `tests/test_coreset.py` (`4 passed in 3.16s` on real 10 local shards + `imgs_0.zip`).
- **Key data discoveries caught & fixed:**
  - **Prompt-slot saturation:** 2 shards (`imgs_8..9`) alone cover `15,655/18,295` global prompt slots; naive full-shard slot stripping destroys >93% of train rows. Added stratified `val_slot_ratio` (default `0.40`, or `0.25–0.30` across 5 val shards) guaranteeing `0` slot overlap while preserving `train_rows_kept=68,073` / `val_rows_kept=10,788` on 10 shards (`100%` action & stratum retention, `falling=2.42% <= 10%`, exact `18.6:1` val ratio).
  - **JSONL vs zip mismatch:** JSONL points to `.jpg` while zips store `.webp`; `pack_tar.py` resolves via `(subdir, idx)` and packs directly from zip (`50/50` packed, `0` missing, zero full-disk unzip).
  - **`.gitignore` bug:** Fixed `data/` -> `/data/` so `src/data/` is tracked by git.

## 2026-12-07 - Phase 0C complete (T4 FP16 fallback): WiSE-Ortho-DoRA VRAM & real PAB2026 2B reranker verified
- **Run:** `scripts/colab_l4_preflight_check.py` on Colab `Tesla T4` (`14.56 GB`, `float16`, after `L4` returned `503`; cost `0.11 CU`, `599.12 CU` remaining, `0` active sessions) -> `runs/phase0_l4_preflight/report_t4_fp16.json`.
- **Part 1 (`WiSE-Ortho-DoRA` 5-step training, T4 FP16 + `GradScaler(init_scale=256.0)`):**
  - `bs=8, grad_ckpt=False`: `6.49 GB` VRAM, `1.64 s/step`, `0 NaN`; `bs=8, grad_ckpt=True`: `3.28 GB`, `2.15 s/step`, `0 NaN`.
  - `bs=16, grad_ckpt=True` (32 imgs/step incl. counterfactuals): **`4.31 GB` VRAM**, `4.26 s/step`, **`0 NaN`** (`bs=16, grad_ckpt=False` fits clean T4 at `11.12 GB`, `3.07 s/step`).
  - **FP16 stability rule:** Default `init_scale=65536.0` caused step-0/1 overflow (`150` NaNs); `init_scale=256.0` + fp32 trainable weights gives `0 NaN` / `0` skipped steps -> proves T4 is a fully viable fallback if L4 hits `503`.
- **Part 2 (`Qwen3-VL-Reranker-2B` FP16 on 30 hard real PAB2026 queries × Top-12 = 360 passes):**
  - Peak VRAM **`4.01 GB`**, **`94.22 ms/pass`** (`0 NaN`) -> projected full **7,800 passes = `12.25 min` on a single T4** (~5–6 min on L4).
  - Flips **`80.0%` (`24/30`)** of hard real Top-1s (`low_margin: 9/10`, `truncated_narrative_formal: 7/10`, `order_perturbed: 8/10`) with strong confidence (`median logit margin=0.452`, `prob margin=0.089` vs B0 `~1e-4–5e-3`).

## 2026-12-08 - Restored Phase 0/1 baseline, implemented Phase 2 & Phase 3, curated 75-shard core-set & packed val_syn_18x
- Recovered 40 wiped Phase 0 & Phase 1A/1B files from transcripts and committed clean baseline (`138284f`).
- Implemented Phase 2 Pillar 1 (`src/models/siglip2_wrapper.py`, `wise_ortho_dora.py`, `losses.py`, `train.py`; `tests/test_phase2_models.py`: 9/9 pass) with DoRA (`r=16`), exact FP32 Gram-Schmidt orthogonalization, text-conditioned `AlphaGate`, WiSE-FT embedding composition, counterfactual-masked InfoNCE + margin + KL loss, and BF16 / FP16 (`GradScaler(init_scale=256.0)`) trainer + HF Hub mirroring.
- Implemented Phase 3 Pillar 2 (`src/rerank/router.py`, `qwen_reranker.py`; `tests/test_phase3_rerank.py`: 7/7 pass) with multi-signal router (batch quantile / streaming margin, Top-5 Jaccard subspace disagreement, collision/truncation, budget cap) and resumable JSONL-cached `Qwen3-VL-Reranker-2B` driver. Full repo suite: `32/32` passed in `9.40s`.
- Downloaded all `75/75` shard JSONs from Drive (`<private-folder-id>`) and ran `src.data.coreset` over `1,013,606` rows (`0` overlapping prompt slots): `200,000` train core-set (`100%` retention of `13,899` actions, `2,190` scenes, `46,295` Action×Scene strata; `falling=4.0%`) + `val_syn_18x` (`1,000` Q × `18,600` G, `100%` GT presence).
- Packed `val_syn_18x` via direct `drive.usercontent.google.com` streaming (`scripts/stream_pack_drive_coreset.py`): `5/5` tars (`val-00070..00074.tar`, `18,600/18,600`, `0` missing, `1.93 GB`), verified with `WebDatasetCounterfactualDataset`.
- `PAB2025` OneDrive share (`Shuyu-XJTU/CMP`) returned `403`/`401` to headless HTTP; requires browser download or Drive mirror into `data/PAB2025/`.

## 2026-12-08 - Train 200k tar packing paused at 26/70 shards (Drive anonymous quota)
- `scripts/stream_pack_drive_coreset.py` packed `26/70` train shards (`0..24, 43`: `74,369/200,000` samples, `0` missing, `7.334 GB`) into `data/tars/train/` before hitting `Google Drive - Quota exceeded` on remaining `44` shards (`25..42, 44..69`).
- `val_syn_18x` (`5/5` shards, `18,600/18,600`, `1.93 GB`) is 100% complete. Resume train packing via authenticated Drive/Colab mount or after quota reset.

## 2026-12-10 - Dataset mirrored to gated public HF repo `tungnguyenlam/CVaicity`
- Created public dataset repo https://huggingface.co/datasets/tungnguyenlam/CVaicity with `gated=manual` (counts toward public, not private, HF storage). Token stored as `HF_TOKEN` in gitignored `.env`.
- Uploaded via `upload_large_folder` from `data/` (allow: `README.md`, `tars/**`, `curated/**`, `AICityChallengeTrack4/**`; `audit/` excluded): `113` files, `9.79 GB` — `26/70` train tars, `5/5` val tars, `75` annotation JSONs, `3` curated manifests. Dataset card at `data/README.md`.
- Remaining `44` train shards: rerun the same upload once Drive sync + packing complete (resumable; skips already-uploaded files). Noted risk: AI City data terms may restrict redistribution even when gated.

## 2026-12-10 - HF sync watcher for remaining train shards
- Added `scripts/hf_sync_watcher.py`: every 30 min uploads `data/tars/*/<split>-NNNNN.tar` shards not yet on `tungnguyenlam/CVaicity` once size+mtime are unchanged for 10 min and the tar parses fully (guards against non-atomic Drive sync; verified: full shard passes, 150 MB truncated copy fails). Exits when 70/70 train shards are on the Hub or after 72 h.
- Launched detached (`nohup caffeinate -i`), PID in `runs/hf_sync/watcher.pid`, log `runs/hf_sync/watcher.log`. First cycle: Hub `26/70` train shards, 0 pending.

## 2026-12-10 - Repo made public, dataset Drive link removed

- `tungnguyenlam/cv-aicity-track4` is now a fresh PUBLIC repo; the old one is kept PRIVATE as `cv-aicity-track4-private`.
- Local `main` history was rewritten to remove the dataset Drive folder link (commit hashes changed). Do not push old history or use `git push --mirror`.
- Do not commit the Drive link again; share it with the team privately.
- 2 local commits (Phase 0–3 code) are not pushed yet.

## 2026-12-10 - Train core-set packing complete (70/70) and on HF Hub
- The full Drive source is now on local disk via Google Drive desktop (`05_SharedResources/AICityChallengeTrack4`: 75 `train_webp/Part N/imgs_*.zip`, 96 GB). All 75 zips open cleanly.
- Symlinked them flat into `data/drive_zips/` (gitignored) and resumed `scripts/stream_pack_drive_coreset.py --existing-zip-dir data/drive_zips --workers 4`. 44 remaining shards packed in 0.9 min with 0 missing. Train total: 70/70 shards, 200,000 samples, 19.73 GB. Log: `runs/pack_train_local/pack.log`.
- `scripts/hf_sync_watcher.py` now retries a failed cycle after 120 s instead of exiting. A transient `RemoteDisconnected` on `dataset_info` had killed it before any upload started.
- Uploaded to `tungnguyenlam/CVaicity` in about 13 min. All 70 train shards are on the Hub and match local sizes. Dataset README now says 70/70, 200k. Drive quota no longer blocks the data pipeline.

## 2026-12-10 - Train core-set zip + HF folder rename
- Added `scripts/pack_coreset_zip.py`, which repacks `data/tars/train/*.tar` into a single stored (uncompressed) zip: `images/<image_id>.webp` + `annotations.jsonl` (tar JSON fields plus `file`). Output is `data/zips/train_coreset_200k.zip`: 200,000 images, 19.45 GB, unique IDs. This lets Colab pull 20 GB instead of the 96 GB raw source.
- On HF `tungnguyenlam/CVaicity`, renamed `AICityChallengeTrack4/` to `annotations/` (commit a3e1413) and updated the dataset README. Local `data/AICityChallengeTrack4/` and `src/paths.py` are unchanged.
- Zip upload to `zips/train_coreset_200k.zip` started in the background (log `runs/pack_zip/upload.log`).
- Zip upload done: Hub size 19,453,767,957 B equals local, with no retries needed.

## 2026-12-10 - B0 eval-server score, PAB2025 recovered, 2025 vs 2026 overlap audit
- **B0 submitted** (`runs/b0_frozen_siglip2/answer.zip`, name `B0_SigLIP2`, General leaderboard; team CV-VINUNI #359): **mAP 42.38 / R@1 30.84 / R@5 57.79 / R@10 66.73**. The plan's ~90.89% (SMART Lab claim) is not reproduced; leaderboard ranks 3-10 are 95-99%. 4 daily / 39 total submissions left.
- **PAB2025** had been moved to the Trash; restored to `data/PAB2025/` (3.0 GB, all 1,978 test images valid, gallery zip CRC-clean).
- **Overlap audit (CRC32 + caption text):** all **1,978/1,978 PAB2025 test images are byte-identical inside the 36,773-image PAB2026 gallery**; PAB2025 `ucc` (5,320) and `multi-weather` (17,802 = 9 weathers x 1,978 corrupted test copies) have 0 byte-identical hits. PAB2026 queries are 1,978 perturbed captions (`change`: all/word/word2/order/order2/spoken/casual/short/concise/narrative/formal); 42 identical to PAB2025 captions. => PAB2025 test labels ~= PAB2026 test labels. **Decision:** do not train, tune, gate, or build submissions on PAB2025 test / multi-weather labels (test leakage); a frozen-model diagnostic only. Plan's Tier-2 "PAB2025" gates need replacing (candidate: PAB2025 `ucc`, real, 0 overlap).
- **PAB2025 train = same 1,013,605 synthetic images/IDs as PAB2026 train** plus `hard_i_id`/`hard_c`/`source_caption`: a GT counterfactual partner per image (normal `goal` <-> anomaly `full`/`wentwrong`, 99.5% different action). Joins 100% onto our 200k core-set by `image_id`, but only 25.2% of anchors have their partner inside the core-set.
- **Fix:** `src/models/train.py` collate now uses `padding="max_length"` (SigLIP2 pools the last token; matches all audit scripts).
- Added `scripts/mine_counterfactuals.py` (Colab L4 run in progress) and `scripts/eval_b0_pab2025.py` (diagnostic, running).

## 2026-12-10 - B0 diagnostic on PAB2025 test (frozen SigLIP2, no tuning)
- `scripts/eval_b0_pab2025.py` on Mac MPS fp32 (776 s) -> `runs/b0_pab2025/report.json`: 1,978 original captions vs 1,978-image gallery: **mAP 76.89 / R@1 65.42 / R@5 90.80 / R@10 95.05**; anomaly 70.33 mAP vs normal 83.46 (action is the weak side). Paired text-image cos 0.174.
- Rules out a broken B0 encoding pipeline: the same images score 42.38 mAP on PAB2026 because of the 18.6x larger gallery and rewritten queries. Diagnostic only; per the leakage decision above, PAB2025 test is not used for tuning or gating.

## 2026-12-10 - Gemini 4 Neon (high) audit of mining / B0 / PAB overlap; fixes applied
- Audit confirmed: mining script logic + parquet/ID schema, `padding="max_length"` fix (transformers 4.57.6 pools `[:, -1]`), PAB2025 B0 numbers, B0 submission parity, 2025/2026 overlap facts, PAB2025 train pair stats.
- **Lowercasing (verified locally):** SigLIP2's Gemma tokenizer does not lowercase; lowercased captions lift frozen B0 on PAB2025 test 76.90 -> **79.08 mAP** (R@1 65.42 -> 67.90). Now `.lower()` in `train.py` collate and `mine_counterfactuals.py`. Should still be confirmed on `val_syn_18x`.
- **Loss bug (verified, fixed):** `WiSEOrthoLoss` kept zero-image placeholders of anchors without a counterfactual as InfoNCE negatives for every query; now masked out (`losses.py`). New regression check in `test_losses_masking_and_finite_gradients` fails on old code, passes now; suite 32/32.
- **Option A leak (verified):** 66,817/132,175 missing `hard_i_id` partners (12,485 for queries) sit in `(subdir, idx)` slots reserved for `val_syn_18x`. Any partner pool must drop those slots, and the trainer needs a partner-only pool (today every tar member is an anchor). Option B is leak-free (0 in-core partners in val slots), but `train.py` samples twins uniformly, so given partners need priority.
- Mining script: `k = min(search_k, n-1)`, atomic progress writes, `--recompute-text`. Colab run restarted at 128,000/200,000 images (resume) with lowercased text; old (non-lowercased) outputs were never uploaded.
- Not changed: bicubic resize in `CCTVAugmentation` (SigLIP2 processor is bilinear, cos 0.985-0.996). Kept for teacher/trainer consistency.

## 2026-12-10 - Decision: Option B (given + mined twins, 200k core-set unchanged)
- User chose Option B. Added `scripts/merge_counterfactuals.py`: per anchor, the PAB2025 `hard_i_id` partner first when it is in the core-set and has a different `action_norm`, then mined twins; writes `counterfactual_index_merged.parquet` (`image_id`, `cf_image_ids`, `cf_is_given`, `cf_cos`) + `merge_report.json`. Reads PAB2025 *train* annotations only.
- Given twins skip the mined-only caption guard on purpose (a caption preferring its true twin is a hard example, not a label error). The rate is reported as `frozen_confusion_on_given`.
- `train.py`: new `load_given_counterfactuals()`; the dataset uses the given twin with probability `--cf-given-prob` (default 1.0), else uniform over all twins. Test `test_given_counterfactual_preferred_over_mined`; suite 33/33.
- Option A (filtered to ~65k leak-free partners and a partner-only pool) is deferred until a given-vs-mined comparison justifies it. Still to confirm: Track 4 rules on using PAB2025 train metadata.

## 2026-12-10 - Counterfactual mining done (Colab L4) + merged index on HF
- `scripts/mine_counterfactuals.py` (lowercased text, bf16, L4; image encode 1,985 s total incl. resume; ~4.8 CU) -> HF `tungnguyenlam/CVaicity/mined/siglip2-so400m-384/` (`img_embs_fp16.npy`, `txt_embs_fp16.npy`, `ids.json`, `counterfactual_index.parquet`, `report.json`). Session stopped.
- Mined (cos>=0.75): coverage **98.86%** (>=1 twin), 97.66% full 3; mean 2.95 twins/anchor; cos p10/p50/p90 0.793/0.864/0.925; same-scene 83.3%; anomaly 98.90% vs normal 98.80%. Coverage vs threshold: 0.80 -> 93.9%, 0.85 -> 75.4%. Guards rejected 465,076 caption-prefers-cf and 123 near-dup candidates.
- Merged (Option B) `counterfactual_index_merged.parquet` + `merge_report.json` uploaded: given 50093 (25.0%), mined-only 148221, no twin 1686 (coverage 99.16%); given dropped for same action 364; frozen SigLIP2 confuses caption with its true twin 2.0% of the time; given-pair img cos p50 0.697.

## 2026-12-11 - Gate 1 B0/B1 on val_syn_18x + PAB2025 ucc; Phase 2 smoke on L4
- New `scripts/eval_stage1.py` (B0/B1 frozen, and M1/M2 checkpoints with a zero-retrain beta sweep; M2 score = (1-b)<t0,v0> + b(1-a)<app> + b*a<act>, frozen anchors via `disable_adapter`). New `scripts/colab_phase2.sh` (fetch / eval_frozen / smoke / train). Report: `runs/eval_stage1/frozen/summary.md`.
- Tier 2 is now PAB2025 `ucc` (5,320 real captions <-> frames, 0 overlap with PAB2026); PAB2025 test is no longer used for gating.
- **val_syn_18x (1k q x 18.6k g), mAP / R@1:** B0 raw 68.03 / 56.80 -> B0 lower 71.05 / 60.30 -> **B1 lower 72.65 / 62.40** (trunc-query mAP 58.49 -> 69.24). **ucc:** B0 raw 24.11 -> B0 lower 25.93 -> B1 lower 26.07 (B1 is a wash on ucc and slightly worse with raw text).
- => Lowercasing is confirmed on both tiers (+3.0 / +1.8 mAP). Gate 1 passes on val_syn_18x, only marginally on ucc. Frozen reference = **B1 lower**.
- Teacher parity: on Colab (transformers 5.24), frozen features vs the cached mining embeddings have cos >= 0.9997 (img and txt, n=128).
- Smoke (L4, bs 32 x accum 4, 30 steps, no NaN, checkpoint ok): vanilla 6.8 s/step, 11.7 GB peak; WiSE 13.2 s/step, 20.3 GB peak; GPU util ~100% (compute-bound). 2 epochs would take ~6 h (M1) + ~11.5 h (M2) on L4, so training moves to A100.
- `train.py`: logs `vram_peak_gb` to stdout; `max_steps` is bounded by the schedule (a resume restarts its epoch); hub mirror creates the private repo if it is missing.

## 2026-12-11 - M1 -> M2 training chain launched on Colab A100
- A100 speed: WiSE 3.1 s/step (L4 13.2), vanilla 1.67 s/step (L4 6.8); bs 32 x accum 4, bf16, 3,124 steps = 2 epochs. Estimates: M1 ~1.45 h, M2 ~2.7 h.
- Chain (`chain.sh` on the VM): `train vanilla_dora m1` -> `eval_stage1 --checkpoint m1` -> `train wise_ortho_dora m2` -> `eval_stage1 --checkpoint m2` (beta 0..0.8). Default hparams (lr 1e-4, DoRA r16/a32 top-6, beta 0.5, lambda1 = lambda2 = 0.5), `--cf-given-prob 1.0` (Option B).
- Checkpoints mirror every 250 steps to private HF model repos `tungnguyenlam/cvaicity-m1` / `cvaicity-m2`.

## 2026-12-11 - M1 (vanilla DoRA) result: large gain on both tiers
- Run `m1` (A100, 2 ep, 3,124 steps, 1 h 30 m, 11.7 GB peak, final loss_total ~0.17); ckpt HF `tungnguyenlam/cvaicity-m1/checkpoint_latest.pt`. Report: `runs/eval_stage1/m1/summary.md` (VM).
- **val_syn_18x** mAP / R@1 (lowercased): B1 72.65 / 62.40 -> **M1+B1 92.37 / 88.00** (M1 64-tok 91.04 / 85.70).
- **ucc (real)** mAP / R@1: B1 26.07 / 15.28 -> **M1+B1 55.31 / 39.66** (M1 64-tok 49.39 / 34.64). Sentence windows now help a lot on ucc (+5.9).
- Leakage check: 0/5,303 ucc captions match any of the 1.01M train captions exactly. The gain is caption-style/domain adaptation (92% of ucc captions start "the image shows" vs 22% of train).
- The Gate 2 bar for M2 is now M1+B1 (92.37 val / 55.31 ucc), not B0.

## 2026-12-11 - M2 (WiSE-Ortho-DoRA) result: Gate 2 passes; beta=1.0 is best
- Run `m2` (A100, 2 ep, 3,124 steps, 2 h 43 m, 20.3 GB peak; final loss_app 0.037 / loss_act 0.074 / loss_kl 0.090); ckpt HF `tungnguyenlam/cvaicity-m2`. Report: `runs/eval_stage1/m2/summary*.md` (VM).
- Beta sweep (lowercased + B1), mAP val / ucc: b=0 72.58 / 26.12 (= frozen), 0.5 91.77 / 49.64, 0.8 94.46 / 56.74, 0.9 94.68 / 57.63, **1.0 94.99 / 57.83** (R@1 91.90 / 42.22). Monotonic in beta on both tiers.
- **vs M1+B1 (92.37 / 55.31): +2.6 val, +2.5 ucc mAP** -> Gate 2 pass (M2 > M1 > B1 on both tiers).
- The frozen-anchor WiSE interpolation does not help: the frozen v0/t0 is ~20-30 mAP weaker than the trained heads, so any (1-b) weight only dilutes. The gain comes from the app/act heads + counterfactual loss. Implication: retrain with a higher train-time beta (0.8-1.0) and/or drop the anchor; the "protect frozen prior" fallback is not needed (no real-domain regression).
- Caveat: beta was selected on the same tiers it is reported on (a 1-D sweep, low risk).

## 2026-12-11 - PAB2026 submission files for M2 (beta=1) and M1 (not submitted yet)
- New `scripts/predict_pab2026.py` (same encoder/scoring as `eval_stage1.py`; lowercased + B1; saves `top50.json` for Stage-2 reranking). Gallery 36,773 imgs encoded at 165 img/s on A100.
- `runs/sub_m2_b1/answer.zip` (M2, beta 1.0): valid 1978 x 10, unique top-1 1786 (collision 18.9%). `runs/sub_m1/answer.zip` (M1): valid, unique top-1 1820 (collision 15.8%). B0 reference on server: mAP 42.38.
- Not submitted: each submission uses daily/total quota (4/day, 39 total at B0 time); awaiting a go-ahead.
- Note: `runs/eval_stage1/m2/summary.md` was overwritten by the beta 0.8-1.0 rerun; the full sweep is in the previous entry.
- A100 session stopped. Colab code upload has a per-file size cap (~1 GB failed silently); upload big files in 140 MB `split` chunks.

## 2026-12-11 - PAB2026 eval-server scores: M2 78.08 mAP, M1 76.69 (B0 42.37)
- Submitted via new `scripts/submit_eval.py` (login -> TUS upload -> finalize; credentials from `~/.config/aicity-track4/eval_server.env`, never printed). General leaderboard.
- **M2_WiSE_b1** (`runs/sub_m2_b1`, M2 beta 1.0 + lowercased + B1): **mAP 78.08 / R@1 67.34 / R@5 91.35 / R@10 94.79** (half split: mAP 76.65).
- **M1_DoRA** (`runs/sub_m1`): mAP 76.69 / R@1 65.72 / R@5 90.85 / R@10 94.24 (half: 75.59).
- B0_SigLIP2 reference: 42.37 / 30.84 / 57.79 / 66.73. => M2 is +35.7 mAP over B0 and +1.4 over M1, the same ordering as val_syn_18x and ucc (offline tiers track the server).
- R@10 is ~95% while R@1 is 67%: most misses sit inside the top-10, which supports Phase 3 reranking on `top50.json`.
- Quota after these: todaySubmissions 2, totalSubmissions 37 (server counters; `isActive` reads false but submissions are still accepted).

## 2026-12-14 - Phase 3 (M3) pipeline: batched reranker, candidate dumps, offline sweep; Colab T4 run started
- `QwenVLReranker.score_batch` / `prepare_inputs` / `score_inputs` (left-padded batch; logits match `score_pair` to 1e-4 on MPS, 6 pairs, mixed caption lengths). `RerankScoreCache.put_many`. `from_pretrained(dtype=...)`.
- Prompt checked against the official `Qwen3-VL-Reranker-2B` script/template: identical system/Instruct/Query/Document layout and yes-no head. Difference: official keeps images up to 1280 visual tokens; we resize to max side 384 -> resolution probe (`res_probe`, 768) queued.
- `eval_stage1.py --dump-topk 50` and `predict_pab2026.py` now write `cands_<ds>.json` (router record contract + `caption_raw`, app/act top-5 Jaccard `subspace_disagree`, `gt_rank` for exact mAP outside top-K).
- New `scripts/rerank_stage2.py` (scores every query's top-K = 100% routing, resumable JSONL, worker-side preprocessing, HF mirror `tungnguyenlam/cvaicity-m3`), `scripts/eval_rerank.py` (`sweep`: budget x policy {router, margin} x K x blend w; `export`: answer.zip, refuses silently-unscored routed queries), `src/rerank/sweep.py`, `scripts/colab_phase3.sh`. Tests: 38/38.
- Decision: score 100% of queries once and sweep routing offline, instead of routing first -> the budget/Pareto curve costs no extra GPU.
- Colab: A100, L4, G4 all 503 on 2026-12-14; running on T4 (fp16 auto-selected when bf16 is not native). Chain: fetch -> cands -> rerank K=10 (pab2026, val_syn_18x, ucc) -> res_probe.

## 2026-12-14 - M3 rerank results: ucc 57.75 -> 71.31 mAP (K10), K20 and 768 px help further
- Scored 100% of queries' top-10 with Qwen3-VL-Reranker-2B: val_syn_18x (T4), ucc (T4), PAB2026 (L4; 384 and 768 px). Caches mirrored to HF `tungnguyenlam/cvaicity-m3/rerank/`. Report: `runs/rerank/phase3_summary.md` (+ `sweep_ms384/sweep.md`).
- **ucc (real)** mAP / R@1: M2 57.75 / 42.07 -> **100%, K10, w0.85: 71.31 / 60.49** (+13.6 mAP). Pure reranker (w1.0) 70.20. Gain grows with budget and does not saturate: router 20% 62.38, 35% 65.36, 75% 70.60.
- **val_syn_18x**: 95.09 / 92.10 -> 97.72 / 96.50 (K10, w0.7). Val saturates at margin-35%, but real data does not, and on real data the multi-signal router beats margin-only routing (+0.9 to +1.4 at 20-35%). The val best-w (0.7) differs from the real best-w (0.85): select on ucc.
- K (1,500 ucc q, w0.85): K10 73.70 -> K15 75.45 -> K20 76.32. Resolution (300 val q): 384 -> 768 px +0.8 mAP / +1.0 R@1; no-op on ucc (320x240 frames). PAB2026 frames are 663x361, so use 768.
- Gate 3 ("substantial gain at <=35% budget") passes (+7.6 mAP at 35%), but 100% routing is cheap (PAB2026 = 20k pairs, ~25 min L4 at 768) and is +6 mAP better, so the submission uses 100%. The routing budget remains a Pareto/ablation axis.
- Decision: M3 submission = 100% routing, K20, w0.85, 768 px. PAB2026 ranks 11-20 at 768 px are scoring on L4.
- Colab ops: T4 eval_stage1 with 8 workers on 2 vCPU / 12 GB got OOM-killed (ucc); use `--workers 2` on T4. `colab exec` times out while the T4 kernel is saturated.

## 2026-12-14 - M3 PAB2026 submission file ready (not submitted)
- PAB2026 ranks 1-20 scored at 768 px on L4 (39,560 pairs; 68.6 ms/pair, 4.8 GB peak). `runs/sub_m3_k20_w085_ms768/answer.zip` (M2 Stage 1 + 100% routing, K20, w0.85, 768 px): valid 1978 x 10, 605 top-1 flips vs M2, unique top-1 1856 (M2: 1786).
- Fallbacks built: `runs/sub_m3_k10_w07` (384 px, K10, w0.7). 384 vs 768 at K10/w0.85: top-1 agree 1781/1978; 768 has more unique top-1s (1860 vs 1842).
- Colab sessions stopped; 8.5 CU used this phase (529.37 left). Awaiting a go-ahead to submit (quota: 4/day).

## 2026-12-14 - PAB2026 eval-server score: M3 91.02 mAP (+12.9 over M2)
- Submitted `runs/sub_m3_k20_w085_ms768/answer.zip` as **M3_K20_w085** (M2 Stage 1 + Qwen3-VL-Reranker-2B on 100% of queries, K=20, blend w=0.85, 768 px).
- Server: **mAP 91.02 / R@1 86.35 / R@5 96.41 / R@10 97.07** (half split: mAP 90.78).
- vs M2_WiSE_b1 78.08 / 67.34 / 91.35 / 94.79 => +12.9 mAP, +19.0 R@1. Consistent with ucc (+13.6 mAP at K10, +17.3 at K20 on 1,500 q); offline tiers keep tracking the server.
- Fallback `runs/sub_m3_k10_w07` not submitted (keeps quota). User gave a standing go-ahead to submit without asking.

## 2026-12-15 - Model sharing on HF Hub: m1/m2 public with model cards
- Decision (user): make the model repos public so teammates can pull them without tokens. `tungnguyenlam/cvaicity-m1` and `cvaicity-m2` are now public, and anonymous download is verified. The dataset `CVaicity` stays gated=manual.
- `tungnguyenlam/cvaicity-m3` stays **private**. It has no weights (the Qwen3-VL-Reranker-2B is used off the shelf), only rerank score caches, including PAB2026 test-set scores. Making it public would publish test predictions during the challenge.
- New `configs/hf_models.yaml` (registry: repo, base model, train/inference notes, mAP/R@1 per tier, taken from the entries above) and `scripts/hf_models.py` (`list` / `pull` / `push` / `card` / `visibility`). Model cards are generated from the registry. Tests: `tests/test_hf_models.py` 2/2 pass.
- Checkpoints hold `trainable_state_dict` (adapters + heads, no backbone), optimizer/scheduler state and `config`: m1 22 MB, m2 52 MB.
- README: new "Trained Models (Hugging Face Hub)" section.

## 2026-12-15 - All models in one HF repo: tungnguyenlam/cvaicity-models (public)
- Decision (user): use one repo for all models instead of one repo per model. It replaces the per-model setup from the previous entry.
- New public `tungnguyenlam/cvaicity-models` with `m1/` and `m2/` (13 checkpoints each + config.yaml + metrics.jsonl, 287 MB / 680 MB). Files were copied from `cvaicity-m1/-m2`, and all 30 LFS SHA-256 hashes match. The root README indexes the models (generated from the registry), and each folder has its own card.
- `configs/hf_models.yaml`: top-level `hub_repo`, and the registry keys are the folder names. `scripts/hf_models.py`: `list` / `pull` / `push` (into `<key>/`) / `cards` / `visibility` (whole repo). Anonymous `pull m2` is verified.
- `train.py`: new `--hub-subdir`, so a run mirrors into a folder of the shared repo. `colab_phase3.sh` now fetches M2 from the new repo. Tests 41/41.
- `cvaicity-m1/-m2` still exist (public, now duplicates); deleting them is pending user OK. `cvaicity-m3` (PAB2026 rerank caches, no weights) stays private.

## 2026-12-15 - Old per-model HF repos deleted; stale docs updated
- With user OK: deleted `tungnguyenlam/cvaicity-m1` and `cvaicity-m2`. Right before deleting, I re-checked that all 30 files exist in `cvaicity-models` with the same SHA-256. Remaining cvaicity model repos: `cvaicity-models` (public) and `cvaicity-m3` (private rerank caches).
- `docs/implementation_plan.md`: run mirroring now points at `cvaicity-models` + `--hub-subdir`, mirrored every 250 steps.
- `docs/figures/ortho_cas_contributions.md` (Dec 10 snapshot that said M1-M4 were untrained) is updated with the measured M1/M2/M3 results and HF links. Changes: status lines (e) in 3.5-3.12, 3.13, 3.15, 3.18; M1/M2/M3 rows in table 5A; section 7 status column; cheat sheet #10; self-check Q8. Recorded findings: beta=1.0 best (frozen anchor does not help), M3 used 100% routing at K20, z-score blend instead of Platt, and the per-component ablations and M4 are still open.
- Older WORKLOG entries still name the deleted repos; they are left as history.

## 2026-12-20 - Phase 4 M4 (M3 + CH-SIA): PAB2026 server 92.60 mAP (+1.58 over M3)
- New `solve_chsia_candidates` (per-query candidate lists, sparse min-weight matching when slack > 0; `solve_chsia` now wraps it, matches dense output), `src/assignment/m4.py` (CH-SIA pick moves to rank 1, rest keeps M3 order), `scripts/eval_assign.py` (`sweep` / `export`), `submit_eval.py --scores N` (reads results + quota). Tests 44/44 (`tests/test_phase4_m4.py`).
- Offline sweep (CPU, solve 7-30 ms): ucc K10 M3 71.31 -> M4 74.52-74.69 (+3.2 to +3.4); ucc first 1,500 q K20 76.32 -> 79.44; val_syn_18x +0.05 (already ~saturated, 999/1000 unique top-1).
- Decision: M4 = K20, w0.7, k_assign 10, assign on the fused z-blend, temp 0.3, slack 3.0, entropy-weighted. Raw-logit assignment hurt val (-0.9), and k_assign 3 was too shallow.
- Submitted `runs/sub_m4_k20_w07_ka10/answer.zip` as **M4_CHSIA_k20**: **mAP 92.60 / R@1 89.33 / R@5 96.51 / R@10 97.07** (half 92.12). vs M3 91.02 / 86.35. Unique top-1 1978/1978; 181 top-1 changes vs the submitted M3.
- Ablations: (e) entropy weighting vs unweighted gives +0.06 to +0.22, so the gain comes from injectivity itself. Slack 0 / 3 / 10 are equivalent. M2 + CH-SIA without a reranker: ucc +7.2 mAP.
- Confound: w also changed (0.85 -> 0.7); offline, M3 at w0.7 alone is worse, so the gain is attributed to CH-SIA.
- Report: `runs/assign/phase4_summary.md`. Next: remaining Phase 4 component ablations (a-d, f) and the full B0 -> M4 table.

## 2026-12-21 - Report v1.3: progress section with measured B0 -> M4 numbers
- Pulled `origin/main` (3c3a81a, Trong Do: `docs/drafts/v0`, `v1.1`, `v1.2`) by fast-forward. New `docs/drafts/v1.3/` = v1.2 + progress update; builds with `tectonic` (4 pages, v1.2 was 3).
- Added Sec. 5 "Progress & Results" with Table 2 (val / ucc / server mAP, R@1/5/10 for B0, B1, M1-M4), the per-stage findings, deviations from the proposal (beta=1, 100% routing, z-blend instead of Platt, ucc instead of PAB2025 test), and the remaining work.
- Table 1: the 90.89 frozen SigLIP2 row is now marked as the number SMART Lab reported, with our measured 42.38 next to it. The 94-97 target is replaced by measured M3 91.02 / M4 92.60. The abstract, hardware paragraph (A100 training, peak 20.3 GB) and milestones are updated.

## 2026-12-21 - Report v1.3: internal names replaced with plain descriptions
- User feedback: the report must not use team-only names. In `docs/drafts/v1.3`, B0/B1/M1-M4 are now cumulative method names ("Frozen SigLIP2", "+ DoRA fine-tuning", ..., "+ collision-aware assign."). "Server" is now Test (PAB2026), `val_syn_18x` is Synthetic val and `ucc` is Real val (the real-camera PAB2025 subset), each defined once.
- Pilot audit codes (Exp 1/1B/2A/2B/2C/3), code identifiers (`sentence_window_score_mean_max`, `hard_i`/`hard_c`) and "Visual Duel"/"Gate 3" are replaced by descriptions. Rule from now on: no internal run ids or config names in the report.
- Also corrected a fact: the ladder had said B1 = long-query + QB-Norm, but QB-Norm was never used. It is now listed under "Changes from the proposal". Still 4 pages; builds with tectonic.

## 2026-12-23 - Rerank v2 (aspect + listwise) code and Colab notebook; local smoke on val_syn_18x
- Scope: rerank only; Stage 1 (M2 top-20) and CH-SIA unchanged. Same model sizes: Qwen3-VL-Reranker-2B (pointwise) and Qwen3-VL-2B-Instruct (query parse + listwise).
- New: `src/rerank/query_parse.py` (query -> appearance/action/scene JSON, falls back to the caption), `src/rerank/aspect.py` (batched `r_full`/`r_app`/`r_act`, one JSONL cache per aspect, M3 caches reused as `full`), `src/rerank/listwise.py` (top-5 in one prompt, 5 cyclic rotations, digit logits), `src/rerank/fusion.py` (z / RRF fusion, exact mAP with Stage-1 `gt_rank`), `scripts/dump_stage1_cands.py` (M2 top-K + `e_app`/`e_act`), `notebooks/rerank_v2_colab.ipynb`, `tests/test_rerank_v2.py` (12 pass; suite 42 pass).
- `cvaicity-m3` holds rerank caches only (no candidate files / Stage-1 scores). UCC cache is complete at K20 only for the first 1,500 queries -> notebook default = UCC dev 1,500 q, baseline M3 K20 w0.85 = 76.32.
- Local A40 (shared, 100% busy) checks: M2 val_syn_18x via the dump script mAP 95.23 / R@1 92.40 (logged 95.09 / 92.10); batched vs single reranker logits differ <= 0.07 (bf16); first parse prompt invented attributes and returned nested JSON (2/4 ok) -> one-shot prompt + flattening: 16/16 ok, no invented attributes.
- 40-query val e2e: val is saturated (M3 100%); alone: r_app 82.98, r_act 88.00, e_app 73.17, e_act 38.54 mAP (embedding action score is weak); listwise-only top-5 R@1 85.0 vs 100 -> early sign that zero-shot 2B listwise may not beat pointwise; decide on UCC.
- Speed on the shared A40: 160 ms/pair pointwise (384 px), 2.6 s/query listwise (5 x 5 images), parse 0.7 s/query, peak 5.3 GB.

## 2026-12-23 - Rerank v2 on UCC dev (1,500 q, K20, 384 px, Colab L4): no gain over M3
- Run: `notebooks/rerank_v2_colab.ipynb` (parse prompt v2: appearance without pose/place). Weights chosen on half A (750 q), reported on half B (750 q).
- M3 reproduced: all 76.17 mAP (logged 76.32; 2.7% of top-20 pairs differ from the original M2 run and were rescored). Half B: M2 56.87 / M3 77.09 mAP.
- R4 fusion (s1, r_full, r_app, r_act, e_app, e_act; z and RRF): best on A = M3 weights, every non-zero r_app / r_act / e_* weight lowers A mAP -> aspect prompts add no information over the full-caption reranker on UCC.
- R5 listwise top-5 (Qwen3-VL-2B-Instruct, 5 rotations): w 0.25 -> B 76.59 (-0.5), w 1.0 -> 70.66, listwise only 60.23 -> zero-shot 2B listwise is clearly worse than pointwise. Final half B: 76.59 vs M3 77.09.
- Parse: 1,489/1,500 ok, but on captions with no person the model can copy the one-shot example (q329: "a man in a red coat..."). Needs a guard if parsing is kept.
- Speed L4: 31-32 ms/pair pointwise, 0.55 s/query listwise, peak 6.3 GB.
- Rules out zero-shot aspect decomposition and zero-shot 2B listwise as M3 upgrades; M3/M4 stay. Next candidates: error analysis (same-video sibling frames), fine-tuning the reranker on hard negatives.

## 2026-12-23 - Rerank K and instruct sweep on UCC dev (1,500 q, 384 px, Colab L4)
- Notebook `notebooks/rerank_k_instruct_colab.ipynb`; M2 Stage-1 top-50, M3 prompt, fused z(rerank) + w_s1 z(s1); w_s1 and choices picked on half A, reported on half B. L4 speed: 34-35 ms/pair.
- GT inside top-K: 87.0 (K10), 91.6 (K20), 93.4 (K30), 94.5 (K40), 95.4 (K50).
- Exp 1, half-B mAP: K10 74.33, K20 77.09 (current M3), K30 77.73, K40 77.86, K50 78.41 (w_s1 0.10; 78.68 at w_s1 0.15). R@1 67.07 -> 68.00, R@10 91.20 -> 93.60. Gain grows with every K step, so K50 is ruled in.
- Exp 3 (first 500 q, K20, 5 instructs): half A gave a near tie (i2_cctv_match 79.60, i1_official 79.54, i0 79.35) and picked i2; half B: i0 77.11, i1 78.59, i2 76.96, i3 77.65, i4 77.45. All 500 q: i0 78.23, i1 79.06 (33 better / 23 worse top-1 vs i0).
- Exp 3b (i2 on all 1,500 q): no gain (K50 B 78.21 vs i0 78.41). The A split was too small (250 q) to pick an instruct; i1_official (Qwen's default instruct) is the only candidate left and needs a held-out check on queries 500-1,500.
- Next: score i1_official at K50 on all 1,500 q and judge on q 500-1,500 only; if K50 holds, rescore PAB2026 ranks 21-50 at 768 px (1,978 x 30 = 59k pairs) and rerun M4.

## 2026-12-24 - Reranker LoRA fine-tuning pipeline (M3-FT) for an H100 box
- Decision: training-free M3 changes are near their limit (K50 +1.3 B mAP on ucc, instruct inconclusive); next lever is fine-tuning Qwen3-VL-Reranker-2B (same size) on the 200k core-set.
- New `src/rerank/finetune.py`, `scripts/train_reranker.py`, `scripts/eval_reranker.py`, `scripts/h100_reranker.sh`, guide `docs/reranker_training.md`, tests `tests/test_rerank_finetune.py`.
- Groups of 1 positive + 7 negatives (1 counterfactual twin p=0.5, 1 random, rest from frozen SigLIP2 caption->image top-32 with caption cos < 0.9 and image cos < 0.97 guards); softmax CE on the M3 yes-no logit with the M3 prompt, so the output is a drop-in reranker. CCTV degradation p=0.5. LoRA r16/a32 on LM projections, vision frozen. Defaults: 60k anchors, 16 groups/step, 3,750 steps, lr 1e-4.
- Checked locally on a shared A40 with val tars and fake embeddings: train, resume, merge, adapter == merged scores (max diff 0.0), eval script end to end; suite 52 passed, 3 skipped. Speed and metrics on real data not measured yet.
- Success rule: ucc half-B mAP at K50 >= base + 1.0 and val_syn_18x not lower.

## 2026-12-24 - H100 guide: Drive work folder download (PAB2025 ucc + ucc candidates)
- New `scripts/fetch_drive_work.py` + `h100_reranker.sh drive`: gdown the Colab work folder (`cvaicity_rerank_v2`, ~380 MB) from `DRIVE_FOLDER_URL` in `.env` (link not in git), lay out `data/PAB2025` (ucc) and `runs/cands/` (M2 top-50 for ucc q 0-1,499, M2 ucc features, zero-shot L4 scores).
- Tested in a temp dir: 5,320 ucc rows, 0 missing images; L4 base cache covers 75,000/75,000 candidate pairs. `eval` takes `REUSE_BASE=1` to skip rescoring the base model.
- `docs/reranker_training.md` now lists every Drive file, its format and whether the H100 run uses it.
- Note: the Drive folder is shared as "anyone with the link" and holds PAB2025 ucc (research-only); restrict it after the H100 run has downloaded it.

## 2026-12-24 - Drive work folder -> gated HF `hieuclc/public/data/` (user decision)
- Decision (user): PAB2025 ucc + ucc candidate/caption files may live in `hieuclc/public` because the repo is gated (manual review), as `tungnguyenlam/CVaicity` already is. Earlier risk note (AI City / PAB terms may limit redistribution even when gated) still applies.
- New `notebooks/drive_to_hf.ipynb` (Colab): uploads `MyDrive/cvaicity_rerank_v2/` (`UPLOAD="needed"`: ucc.zip, ucc.json, cands_ucc_n1500_k50.json, img_ucc_m2.npz, rerank_ucc_full_ms384.jsonl, 331 MB; or `"all"`, 369 MB) to `data/`, refuses ucc files if the target is public and not gated, then checks sizes.
- `scripts/fetch_drive_work.py` reads `HF_WORK_REPO` (HF copy, preferred) before `DRIVE_FOLDER_URL`; guide updated. HF branch not run yet (data/ not uploaded).

## 2026-12-24 - M3-FT run m3ft_r16 on H100: ucc K50 half-B mAP 78.28 -> 80.90 (+2.62), rule passed
- Run `m3ft_r16`: guide defaults (60k anchors, 3,750 steps, 16 groups/step, lr 1e-4, LoRA r16 LM-only, 384 px); micro-batch 4 x accum 4 (8 and 16 groups OOM on 80 GB). 2.43 s/step, 45.6 GB VRAM, 3.5 h train, job total 3.79 GPU-h on 1 H100.
- Train val (500 anchors): acc/MRR 94.8/96.97 (step 0) -> 98.2/98.78 (step 3750).
- ucc (1,500 q, M2 top-50, base rescored on H100, w_s1 on half A): B_mAP base -> ft: K10 73.58 -> 74.19, K20 76.56 -> 78.01, K30 76.96 -> 79.63, **K50 78.28 -> 80.90 (paired bootstrap 95% CI +1.19..+4.04)**; K50 B_R@1 68.00 -> 71.47. Notebook fusion (0.85 r): K50 78.35 -> 80.76.
- val_syn_18x (1,000 q, K20): B_mAP 97.50 -> 98.25, B_R@1 96.2 -> 97.4. Decision rule (ucc K50 >= base + 1.0, val not lower): passed. Keep `adapter_final/` + `merged/`.
- Checkpoints on ucc K50 B_mAP: 1000 78.94, 1250 79.55, 2000 80.50, 2500 81.52, 3000 79.80, final 80.90; half A is flat (78.1-78.3), so pick the final model, not the half-B best.
- Noise: L4 vs H100 base scores (mean |diff| 0.04 logit) already move K50 B_mAP by 0.67 -> report CIs from now on. Score ensembles (base+ft, checkpoint average) do not beat the final model (80.38 / 80.74): ruled out.
- Code: `chat_inputs(device=)` + `BatchedPointwiseScorer` preprocess images on the GPU (identical pixels, ~56 -> ~152 pairs/s on ucc). Training collation unchanged.
- Report: `runs/m3ft_r16/report_m3ft_r16.md`. Next: PAB2026 test at 768 px once the Phase 3-4 M3/M4 scripts are in the repo.

## 2026-12-24 - Reranker SFT: merged model checked; HF PR opened to cvaicity-models
- Source: `hieuclc/public` `experiments/m3ft_r16/` (H100 run above). SHA256 of merged `model.safetensors`, `tokenizer.json` and the adapter match the Hub.
- Merged weights = base + (alpha/r)·B·A exactly on all 196 LoRA targets (max diff 0); 429 other tensors identical. On 20 val_syn_18x queries x K10: merged and adapter scores identical; logits much wider than base (GT ~+9.5, others ~-27.5 vs +1.6 / -0.5). z-score fusion unaffected; a softmax/temperature step tuned on base logits (CH-SIA in M4) must be re-tuned.
- Applied the H100 GPU-preprocessing patch (`chat_inputs(device=)`, `BatchedPointwiseScorer`) locally, not committed: identical logits to the CPU path (max diff 0.0); suite 52 passed, 3 skipped.
- New HF folder name (no m-numbers): `qwen3-vl-reranker-2b-sft/` (merged model + README + `training/`). First PR attempt got 403 (token lacked the external-PR permission); after the user added it: PR https://huggingface.co/tungnguyenlam/cvaicity-models/discussions/1 (open, 22 files, `model.safetensors` sha256 matches; root README table + tags updated; main untouched until merged).

## 2026-12-25 - PAB2026 end-to-end driver for the SFT reranker (M2 -> SFT rerank -> M3 / M4)
- Upstream `main` (6 commits ahead of `reranker-sft`) adds the M3/M4 scripts (`rerank_stage2.py`, `eval_rerank.py`, `eval_assign.py`, `m4.py`); test merge into this branch: no conflicts, 63 passed / 3 skipped (CPU; 3 old phase-2 tests OOM on the shared GPUs, also on upstream alone).
- HF model PR #1 (`qwen3-vl-reranker-2b-sft/`) is merged. A teammate is scoring PAB2026 K20 at 768 px with it (`tungnguyenlam/cvaicity-m3/rerank/pab2026_sft_ms768.jsonl`, 1,218/1,978 queries at check time); its ids match the test gallery and index (24,352/24,352 pairs).
- PAB2026 test files come from the Drive file ids already in `scripts/kaggle_exp2_exp3_audit.py`: 1,978 queries, 36,773 gallery jpg (1.07 GB). Gallery max side p10/p50/p90 = 180/296/864 px; 45.9% > 384 px, 13.5% > 768 px (so 768 vs 384 changes about half the images).
- New `scripts/pab2026_e2e.sh` (test, fetch, check, cands, rerank, export): M3 export w0.85 and M4 on the fused z-blend with the 92.60 config (w0.7, k_assign 10, temp 0.3, slack 3.0), K20 and K50. Fused-z assignment is scale-free, so the wider SFT logits need no retune.
- Smoke on a fake 12-query / 150-image test set (real M2 + SFT model, merged tree): all steps run, answer.zip valid; `test` and `fetch` checked against the real files (gallery byte-identical, SFT weights identical to the checked merged model).
- Not run on the real test set yet (local GPUs fully shared: ~5 pairs/s). Planned submissions: M4-SFT K20 (same config as 92.60, isolates the reranker), M4-SFT K50, M3-SFT K50.
- Colab version: `notebooks/pab2026_sft_e2e_colab.ipynb` (gitignored folder; copy in the parent dir). Clones GitHub `main` (no uncommitted code needed), public HF only, caches test files / M2 candidates / rerank JSONL / answer files on Drive `cvaicity_pab2026_sft/`, merges the teammate cache, exports M3/M4 SFT K20+K50 and a base-cache M4 K20 sanity export; submit cell guarded by `SUBMIT = False`. Cells syntax-checked and the cache-merge helper unit-checked; not run on Colab yet.
- Teammate SFT cache check: 24 random pairs rescored here (A40, raw captions, 768 px) differ by mean 0.26 / max 1.03 logit (logit std 8.1); lowercased captions differ 3x more, so the teammate used raw captions (same settings). Notebook default changed to score all 98,900 pairs from scratch (`SEED_TEAMMATE_CACHE = False`, +~35 min on L4) so every query's scores come from one GPU run.

## 2026-12-25 - PAB2026 server: SFT reranker (m3ft_r16) hurts at K20 / 768 px
- Same pipeline and config as the base submissions, only the reranker swapped for `qwen3-vl-reranker-2b-sft` (cache `pab2026_sft_ms768.jsonl`, raw captions, 768 px, K20).
- M3: base 91.02 / R@1 86.35 -> SFT 89.61 / 84.23 (-1.41 mAP, -2.12 R@1). M4 CH-SIA: base 92.60 / 89.33 -> SFT 91.54 / 87.71 (-1.06 mAP, -1.62 R@1). R@5/R@10 unchanged (top-1 ordering got worse, not recall).
- Offline proxy did not predict this: ucc half-B K20 with the 0.85 fusion was +0.95 (CI [-0.48, +2.41], not significant); the significant gain was only at K50.
- Likely causes (untested): trained at 384 px but run at 768 px, and ucc frames (320x240) cannot show that mismatch while 46% of PAB2026 gallery images are > 384 px; synthetic train captions vs PAB2026 caption style; SFT logits are much sharper, so wrong confident scores dominate the z-blend at w 0.85.
- Recommendation (not yet a team decision): keep the base reranker for M3/M4 submissions. Untested follow-ups: SFT at 384 px, z-ensemble base+SFT, lower w; retrain with rewritten captions and --max-side 512+.

## 2026-12-25 - Top-team study + base-K50 control notebook (parallel rerankers on one GPU)
- Read the code of Xiilab (#1, 99.30) and hiensumi (#3, 98.35). Gap is mostly Stage 1 (their R@10 100 / 99.9 vs our 97.07; Xiilab single anchor R@1 87.11 vs M2 67.34). Xiilab's fine-tuned Qwen3-VL-Reranker-2B differs from m3ft_r16: ~1024 vision tokens, bidirectional loss (text flips + image hard negatives from anchor top-1 failures), adopted after only 7,000 examples (step picked on ucc pairs), used as an ensemble member (weight 0.2) not a replacement.
- The SFT server scores logged above were a teammate's K20 run; the K50 SFT files (`sub_m3sft_k50_ms768`, `sub_m4sft_k50_ms768`) are not submitted yet.
- New `notebooks/pab2026_k50_parallel_colab.ipynb` (gitignored dir, copy at repo parent): `RERANKER = "sft"` drops and re-scores the 29,952 teammate pairs in the SFT cache, `"base"` is the control; reranker on M2 top-50 at 768 px, `NPROC` rerank_stage2 processes per GPU on balanced shards (per-shard caches on Drive, merged and deduplicated; cut lines dropped), then M3/M4 export at K20/K50 and a top-1 comparison with the SFT files. CPU smoke (2 processes, 5 real queries): 15/15 pairs merged.

## 2026-12-25 - PAB2026 server: M4_SFT_K50 92.08 (still below base K20 92.60)
- `M4_SFT_K50` (SFT reranker, M2 top-50, 768 px, CH-SIA w0.7 / k_assign 10 / fused / temp 0.3 / slack 3.0): **mAP 92.08 / R@1 88.22 / R@5 96.61 / R@10 97.62**. Submitted 22:00 from the earlier notebook's files (SFT cache that still had the 29,952 teammate pairs).
- vs M4 base K20 (92.60 / 89.33 / 96.51 / 97.07): -0.51 mAP, -1.11 R@1, but R@10 +0.55. vs M4 SFT K20 (91.54): +0.55 mAP.
- Reading: K50 adds recall (R@10 up), the SFT reranker still orders the top worse than base. ucc over-predicted SFT at K20 (+0.95 offline vs -1.06 on the server); at K50 the offline gain was +2.4 over base K50, which is not on the server yet. m3ft_r16 is not used further.
- Next (proposed): base reranker at K50 (`pab2026_k50_parallel_colab.ipynb`, `RERANKER = "base"`), which keeps the base ordering and adds the K50 recall. Quota: 2 daily / 32 total left.

## 2026-12-26 - PAB2026 server: M4_base_K50 93.01 (new best)
- `M4_base_K50` (base Qwen3-VL-Reranker-2B, M2 top-50, 768 px, M3 fusion w 0.85 / budget 1.0, CH-SIA w0.7 / k_assign 10 / fused / temp 0.3 / slack 3.0), from `pab2026_k50_parallel_colab.ipynb` with `RERANKER = "base"`: **mAP 93.01 / R@1 89.48 / R@5 97.37 / R@10 97.98**.
- vs M4 base K20 (92.60 / 89.33 / 96.51 / 97.07): +0.41 mAP, +0.15 R@1, +0.86 R@5, +0.91 R@10. vs M4 SFT K50 (92.08): +0.93 mAP, +1.26 R@1, so SFT costs about 1 point at both K20 and K50.
- Reading: K50 mostly adds recall; rank-1 ordering barely moved. Remaining gap to #1 (99.30 / R@1 98.74 / R@10 100): about 2% of queries have GT outside the top-10, about 7.9% have GT in the top-5 but not at rank 1. Ordering is now the larger loss.
- Next (proposed, not decided): ucc error analysis of rank-1 misses; stronger Stage-1 signal (zero-shot Ops-ColQwen3-4B rescoring the M2 top-200 + RRF) and/or a second zero-shot reranker (Qwen3-VL-Reranker-8B) as an ensemble member. Quota: 1 daily / 31 total left (assuming one submission today).

## 2026-12-26 - ucc error analysis: sibling frames dominate ucc, but PAB2026 has almost none
- CPU only, 1,500 ucc q, M2 top-50, base reranker 384 px (L4 cache). Reproduced M3 K20 76.17, M4 K20 79.50, M3 K50 77.98, M4 K50 81.66 mAP. Report: `results/ucc_error_analysis_2026-12-26.md`.
- M4 K50 rank-1 misses (% of all queries): sibling frame of the GT video 14.2 (GT then at rank 2: 120/213), other class 6.5, GT outside top-50 4.6 (1.4 of them with a GT sibling inside), other video same class 0.9. K50 raises "other class" vs K20 (4.7 -> 6.5): deeper lists bring in distractors.
- Reranker is nearly indifferent on these misses: logit(top-1) - logit(GT) median 0.05, < 0.25 for 78%, and < 0 (reranker preferred the GT) for 40%, so fusion / CH-SIA moved those GTs down.
- Thumbnail near-duplicate check: NN cosine > 0.95 for 72.0% of ucc images vs 1.6% of the PAB2026 gallery (median NN 0.982 vs 0.739). ucc over-weights sibling-frame errors as a dev set, a likely reason ucc gains did not transfer (SFT K20: +0.95 offline, -1.06 server).
- Built but parked (user: follow the top teams' choices less, for novelty): `scripts/stage1_colqwen.py` (zero-shot Ops-ColQwen3-4B re-scoring of the M2 top-N + z/RRF fusion + `eval` of M3/M4 per tier with bootstrap CIs; CPU smoke on real ucc images and fake-score tests passed) and `notebooks/stage1_ops_colab.ipynb`. Kept as a baseline only, not as a contribution.

## 2026-12-26 - Stage-1 caption bridge (zero-shot): code + Colab notebook, CPU smokes
- Direction chosen by the user (own method, not a top-team choice): a VLM captions every gallery image, a text embedder matches the query caption to the gallery captions, and `alpha * z(M2) + (1 - alpha) * z(text)` is fused over the whole gallery (row z-scores, exact GT rank). Motivation: PAB2026 queries are VLM-style text ("The image shows ..." and paraphrases, median 47 words), so text-text matching sidesteps the synthetic-to-real image gap of M2. Xiilab recaptions training data, UIT uses visual retrievers; neither matches against gallery captions.
- New `scripts/stage1_caption_bridge.py` (`caption` resumable / sharded, `embed` Qwen3-Embedding last-token pooling, `sweep` alpha on half A with ucc video-level metrics, `fuse` -> records top-N, `eval` M3/M4 per tier), shared helpers moved to `src/retrieval/stage1_fusion.py` (`stage1_colqwen.py` now imports them), `dump_stage1_cands.py --save-sims` (fp32; fp16 created ties: alpha 1 matched M2 GT rank for only 1444/1500 q). Notebook `notebooks/stage1_caption_bridge_colab.ipynb` (gitignored, copy at repo parent): ucc validation, gate (M4 K50 half-B >= +0.5), then PAB2026 M4 K50 export, `SUBMIT = False`.
- Defaults: captioner Qwen3-VL-2B-Instruct (640 px max side, 200 new tokens), embedders Qwen3-Embedding-0.6B and -4B (picked on ucc half A), top-200 fused candidates, reranker K50 unchanged.
- CPU checks: 3 real ucc captions (content matches the reference captions); embed on them: query 0 -> its own frame 0.70 > sibling 0.62 > other video 0.52; sweep / fuse on full ucc with synthetic embeddings; M2 top-200 dump on CPU (mAP 58.98; top-50 set overlap with the GPU file 0.993, so the notebook checks set overlap, not order). Tests: 53 passed, 3 skipped (test_phase2_models skipped: pyarrow / numpy mismatch in the local env).
- Not run: captioning at scale (local A40s are all in use by other users). Caption throughput on L4 not measured yet.

## 2026-12-26 - Caption bridge on ucc (Colab L4): Stage 1 +3.6 mAP, but only +0.2 after rerank + CH-SIA at K50
- Run: `stage1_caption_bridge_colab.ipynb`, captioner Qwen3-VL-2B-Instruct (3 processes, 2.9 img/s summed, 16 GB, 5,320 images in 31 min), embedders Qwen3-Embedding-0.6B / 4B. Half A picked 0.6B, alpha 0.9 (weight of z(M2)).
- Stage 1, half B: M2 56.87 -> M2+cap 60.46 mAP (+3.59, CI [+2.13, +5.01]); R@1 41.47 -> 45.60, R@50 95.20 -> 96.13. Text only is weak: 32.1 mAP (frame level), 56.9 (video level) vs M2 56.9 / 76.8.
- Video level (sibling-free, closer to PAB2026): best alpha is lower (0.7): B video mAP 76.79 -> 81.73 (+4.9); frame level prefers 0.9 because captions of sibling frames are near-identical.
- After the base reranker (384 px), half B dmAP vs M2: M3 K20 +1.03 [+0.03, +2.09], M4 K20 +1.03 [-0.22, +2.25], M3 K50 +0.83 [-0.01, +1.70], M4 K50 +0.22 [-0.68, +1.18] (82.32 -> 82.54). Gate (M4 K50 >= +0.5) not passed; PAB2026 not run. 7,721 new top-50 pairs scored (36.7 ms/pair).
- Reading: the text channel reaches the final score only through s1 (0.1 of s1, s1 is 0.15 of M3): about 1.5% weight. Its gain is mostly absorbed by K50 reranking. Next (proposed): separate fusion weight for the text channel at M3/M4 (offline on the existing caches, CPU), video-level metrics after rerank; PAB2026 captioning (~3.5 h on L4 at 2.9 img/s) only if that helps.

## 2026-12-26 - Caption bridge: own text weight in the final fusion does not help (ucc, offline)
- Same candidates (caption-fused top-200, alpha 0.9) and reranker cache; final = w z(rerank) + (1 - w) z(c z(M2) + (1 - c) z(text)), w in 0.5-1.0, c in 0-1, picked on half A; baseline M2 also gets its w picked on half A. Table: `results/caption_bridge_fusion_ucc_2026-12-26.md` (script in scratchpad: cb_ucc_fusion.py).
- Half-A M4 K50 mAP falls monotonically as the text weight grows (c 1.0 -> 0.0: 82.2 -> 79.3 at w 0.85): once the reranker has scored the pair, the caption channel only adds noise.
- Best on half A, half B vs M2: M4 K50 +0.56 [-0.61, +1.78] (video level +0.45 [-0.41, +1.34]); M4 K20 +0.74 to +1.63 depending on the c grid; M3 K50 +0.58 [+0.06, +1.20]. The gain comes from the candidate set (recall), not from the score.
- Reading: captioner (Qwen3-VL-2B-Instruct) and reranker (Qwen3-VL-Reranker-2B) share the backbone family, so the caption carries little the reranker does not already see. Decision (proposed, not run): do not spend ~3.5 L4 hours captioning PAB2026 for an expected <= +0.5 at K50; keep the caption bridge as a reported negative / small-positive result.

## 2026-12-26 - Zoomed-view reranking: code + Colab notebook (next after the caption bridge)
- Probe (Faster R-CNN COCO on 200 random images each, CPU): PAB2026 gallery median 304 x 214 px, 2 people/img, none in 4%, people union box 35% of the image (median), tallest person 63% of the height; ucc 320 x 240, 1 person, none in 34%, union 15%. `resize_for_qwen3` never upscales, so at 768 px about half of PAB2026 still reaches the reranker at ~70 visual tokens.
- New `scripts/person_zoom.py`: `detect` (people boxes, resumable), `score` (reranker logit on an upscaled view: `full` = whole image to the max side, `person` = union of people widened 15% to the max side; own cache, `--shard i/n`), `eval` (logit = lam * full + (1 - lam) * view on the top-K; lam and M4 w picked on half A; half-B CI vs the plain pipeline; ucc video-level metrics), `blend` (blended cache for the unchanged `eval_assign.py export`).
- Notebook `notebooks/person_zoom_colab.ipynb` (gitignored, copy at repo parent): ucc with both views at 768 px for the top-10 (15,000 pairs per view), gate = picked view's M4 K50 half-B CI above 0, then PAB2026 (93.01 candidates and base K50 cache, 19,780 view pairs) -> `M4_zoom_K50`, `SUBMIT = False`.
- CPU checks: detect + both views on 3 ucc queries (person-crop logits are lower than full-image ones: the crop drops the scene the captions describe; blend weight decides); eval with a synthetic crop cache (lam 1 reproduces M3 K20 76.17 / M4 K20 79.50); blend leaves pairs without a view untouched. Not run on GPU yet.

## 2026-12-26 - Zoomed-view reranking on ucc: full-image upscale helps, person crop does not
- Colab L4, `scripts/person_zoom.py`, commit 178616e. Second reranker pass on the top-10 per query at 768 long side (upscaled), blended with the base logit. Report: `results/person_zoom_ucc_2026-12-26.md`.
- View `full`, picked on half A lam 0.5, w 0.8: M4 K50 half B 81.97 -> 83.73 (+1.76 [+0.50, +2.97]), R@1 73.87 -> 76.80; video level +0.42 [-0.24, +1.12]. M3 K20 +2.22 [+0.73, +3.74]. Gains are stable for lam 0.25-0.75.
- View `person` (crop): no gain (picked lam 0.75, M4 K50 +0.57 [-0.61, +1.66]); lam <= 0.5 hurts by 2-10 points. Losing the scene context costs more than the zoom gains.
- The sibling-free (video-level) gain is not significant, so the PAB2026 gain may be smaller than on ucc. The upscaled view alone (lam 0) gives +1.25 [-0.25, +2.81]; blending adds a little more, so part of the gain may come from averaging two noisy scores rather than from resolution.
- PAB2026: 19,780 view pairs, 3 processes, 7.7 pairs/s (43 min). Exported `sub_m4zoom_full_k50` (M4, w 0.8, lam 0.5); top-1 differs from the 93.01 submission on 83 of 1978 queries. Not submitted yet.

## 2026-12-26 - Server: M4_zoom_K50 = 93.8032 (new best, leaderboard rank 14)
- Submission `sub_m4zoom_full_k50`: M4 K50 with the full-image upscaled view (768) blended into the reranker logit, lam 0.5, w 0.8. Code: `scripts/person_zoom.py`.
- mAP 93.8032 / R@1 90.8493 / R@5 97.3205, compared with M4_base_K50 93.0137 / 89.4843 / 97.3711: +0.79 mAP, +1.37 R@1, R@5 unchanged. The ucc half-B gain was +1.76 and the video-level gain +0.42, so the server gain sits between them.
- Leaderboard: teams at rank 11-13 score 94.55-94.78 with R@1 90.5-90.8 (same as ours) but R@5 98.9-99.0 (ours 97.3). The remaining gap is at R@5, i.e. queries whose GT ranks far down, not top-1 precision.

## 2026-12-26 - Confidence-routed deeper reranking: code + Colab notebook (next after the zoom view)
- Why: at 93.80 our R@1 (90.85) matches leaderboard ranks 11-13, but R@5 is 97.3 vs ~99, and at 93.01 R@10 was only +0.6 over R@5, so the remaining gap is queries whose GT ranks far down (likely outside the reranked M2 top-50). On ucc, M2 puts the GT at ranks 51-100 for 32/1500 queries (2.1 %).
- Offline check on ucc: label-free signals flag GT > 50. Best plain reranker logit over the top-50 (`maxlg`): AUROC 0.86. M2 score spread rank 1 to rank 50 (`s1gap`): 0.86. Top-1/top-2 logit gap: 0.53, useless. The lowest 20 % by `maxlg` hold 19 of the 32 GT-in-51-100 queries.
- Method: only the most unsure fraction of queries (rank-based, so it transfers across logit scales) gets ranks 51-100 reranked. M3 / CH-SIA run with a per-query depth. The zoomed view (lam 0.5) is kept; deep pairs that reach a top-10 get it too.
- Code: `scripts/deep_rerank.py` (extend / todo / view-todo / eval / export). `scripts/person_zoom.py score --view base` = plain image, downsized only; rescoring 6 cached ucc pairs on CPU matched the cache within 0.04 logit. Functional test with fake deep logits: frac 0 reproduces M4 K50 half B 81.97. Tests: 53 passed.
- Notebook `notebooks/deep_rerank_colab.ipynb` reuses the zoom notebook's Drive caches. ucc: score ranks 51-100 for all queries (~67k pairs at 384 px), then pick signal x fraction x w on half A, half B vs no routing. Gate: CI > 0. Then PAB2026: M2 top-100, picked fraction only, export `M4_deep_K50`.

## 2026-12-26 - Method summary for the team: docs/method.md
- New `docs/method.md`: pipeline (M2 -> zero-shot reranker + upscaled view -> M3 -> CH-SIA), server score per step, dev protocol (ucc halves, bootstrap CI, sibling bias and video-level mAP), what did not help, the deep-rerank work in progress, and how to reproduce the 93.80 run. Linked from README.
- `reranker-sft` is 6 commits ahead of `main` and 0 behind, so the merge is a fast-forward.

## 2026-12-26 - M5: larger models in both stages; ucc 79.40 -> 88.97 mAP
Words used in the M5 and M6 entries: "8B" and "2B" are Qwen3-VL-Reranker-8B and -2B. `ucc` is 1,500 labelled queries on real CCTV frames: settings are chosen on half A, results are reported on half B. `[a, b]` is a 95% confidence interval; if it contains 0, the change may be noise.

How M5 ranks images for one query (scores are z-scored per query before they are added):
1. Shortlist 50 images with 0.6 x M2 + 0.4 x Qwen3-VL-Embedding-8B (used as released, no training).
2. The 8B reranker scores all 50 at 768 px. Its score weighs 0.9, the shortlist score 0.1.
3. The 2B reranker scores the best 10 again; its score is added with weight 0.5.
4. Each image can answer only one query. An image wanted by several queries gets a "price" that lowers its score for all of them (`src/assignment/price_rank.py`); then CH-SIA, the matching step of M4, sets rank 1.

| Steps used (ucc half B) | mAP | R@1 |
|---|---|---|
| Team M4 (K20), for comparison | 79.40 | 71.87 |
| 1 | 70.64 | 56.40 |
| 1 + 2 | 83.78 | 74.67 |
| 1 + 2 + 3 | 85.15 | 76.93 |
| 1 + 2 + 3 + CH-SIA | 88.75 | 83.20 |
| 1 + 2 + 3 + prices + CH-SIA = **M5** | **88.97** | 83.07 |

- M5 vs M4: +9.56 [+7.42, +11.78]. The price step adds only +0.22 [-0.13, +0.56], so its benefit is not proven here.
- The two shortlist models complement each other: the correct image is in the top 50 for 95.98% of queries with M2, 96.60% with Qwen, 98.70% with both (5,320 queries, equal weights).
- No gain, dropped: a second 8B pass with Qwen's official instruction.
- Bug fixed: the embedding model once loaded with random weights and no error (0 of 749 weight names matched). Missing weights now stop the run.
- Not used for any choice: PAB2025 test labels, PAB2026 predictions, server scores.
- Open question for the organisers: M4 and M5 match images over all test queries at once. This may count as the forbidden "post-processing adjustment".

## 2026-12-26 - M5 on the server: 96.17 mAP, new best; what it still gets wrong

| Submission | mAP | R@1 | R@5 | R@10 |
|---|---|---|---|---|
| M4_base_K50 | 93.01 | 89.48 | 97.37 | 97.98 |
| M4_zoom_K50 | 93.80 | 90.85 | 97.32 | 97.98 |
| **M5_8B_2B_price** | **96.17** | **93.88** | **98.89** | **99.44** |

- Where the correct image is, out of 1,978 queries: rank 1 for 1,857, ranks 2-5 for 99, ranks 6-10 for 11, lower for 11. So about 73% of the lost mAP comes from picking the wrong image among the top 5. A better shortlist could add at most about 0.6.
- `ucc` differs from PAB2026: it has 5 near-identical frames per video, PAB2026 has almost none. "One-frame ucc" removes this: keep one frame per video, repeat for each of the 5 frames, average.
- One-frame ucc ranks the methods in the server's order, but its values are up to about 5 points off: M2 83.52 (server 78.08), M4 K20 90.51 (92.60), M5 96.61 (96.17).
- On one-frame ucc the 2B step does not help (without it: +0.05 [-0.32, +0.45]). Its earlier gain came from telling frames of the same video apart. CH-SIA still helps (+0.55).
- A longer shortlist is not worth it: the correct image is in the top 20 / 50 / 100 for 99.47 / 99.87 / 100% of queries.
- M5 shows when it is unsure: the gap between its two best scores is small. The 15% of queries with the smallest gap hold 87% of the errors that can be fixed inside the top 5.
- PAB2026 images are small (52% have a longer side under 384 px) and M5 never enlarges them.

## 2026-12-26 - M6: a second look at unsure queries; worse than M5 on the server (96.02)
- Idea: take the 40% of queries where M5 is least sure and score their top 10 again in two new ways (`scripts/second_look.py`).
  - Enlarged images: the 8B reranker sees small images scaled up to 768 px.
  - Reverse captioning: how likely is Qwen3-VL-8B-Instruct to write the query text when it sees the image? (`src/rerank/caption_lik.py`)

| mAP | One-frame ucc | 764 new videos, reworded captions | Server |
|---|---|---|---|
| M5 (no 2B step on the new videos) | 96.61 | 97.28 | **96.17** |
| + enlarged images | 96.90 | 97.99 | not submitted |
| + both, 2B step removed = M6 | **98.03** | **98.28** | 96.02 |

- Why captions were reworded: 99.7% of ucc captions start like "The image shows ...", but only about 20% of PAB2026 queries do.
- Both offline tests predicted a clear gain (+1.42 [+0.85, +2.06] and +1.00 [+0.33, +1.75]). On the server M6 lost 13 correct images at rank 1 and gained 10 in the top 5.
- The cause is not known, because M6 changed two things at once. Removing the 2B step alone changes 77 rank-1 images on PAB2026; M6 changes 157.
- Main suspect: reverse captioning. It disagrees with the 8B on 37.8% of the unsure PAB2026 queries, but only on 16-22% in the two offline tests. Enlarged images behave alike on both (12-15%).
- Checked, not the cause: wording (reworded captions are as hard to predict as PAB2026 ones) and difficulty (the hardest ucc queries gained the most).
- Lessons: change one thing per submission, and compare such disagreement rates with ucc before submitting. A confidence interval says nothing about how different ucc is from PAB2026.

## 2026-12-26 - Decision: stop at M5 (96.17 mAP)
- M5 is the final method (user decision). The code reproduces the submitted file exactly (`runs/m5/sub_m5_final`). The M6 code stays in the repo as a negative result.
- Built but not submitted: `runs/m5/sub_m6_m5first` (rank 1 from M5, ranks 2-10 from M6; expected about 96.2-96.3) and `runs/m5/sub_m6_up` (M5 + enlarged images only). The first was designed after seeing server scores, so its score would not be an independent test.
- Why stop: combining released models no longer gives large gains. What is left is choosing between look-alike images (R@1 93.9, R@10 99.4), which needs a reranker trained on such pairs.
- Before training one, build a test set that gives the server's order M5 > M6 > M4 > M4 with the fine-tuned 2B. `ucc` was wrong about both M6 and the fine-tuned 2B.
- Scores, settings and submission files are also on the RunPod volume, in `aicity_t4/runs/m5`.

## 2026-12-26 - M5 + zoom: RunPod runner (no training), not run yet
- Goal (user): combine M5 (96.17) with the upscaled-view reranking that gave M4 +0.79 on the server (93.01 -> 93.80). One change only vs M5: the top-10 of every query (M5 order) is scored again on the upscaled image ("768u": smaller images enlarged to 768) by the 8B and by the 2B reranker; their weights are picked on ucc-1f half A with M5's own 2B pass kept at its submitted weight. M6 differed: only the unsure 40%, plus caption likelihood, and the 2B pass removed.
- Code (branch `feat/m5-zoom`, local, from `feat/m5-hybrid-8b-sinkhorn`): `scripts/second_look.py` gets `--pool` (pool tag, so `pool_<d>@doubt.json` of M6 is not overwritten), `--rr2 keep` and the share of rank-1 changes vs M5 (eval on ucc-1f, export on PAB2026; compare them before submitting, the M6 lesson). New `scripts/runpod_m5_zoom.sh`: select (`--frac 1 --pool all`) -> reuse M6's 8B `up768u_*` pairs -> score 8B and 2B views -> eval -> verify on the holdouts `ucc@s` / `ucc@h` (if their first pass exists; `SKIP_H=1` skips) -> export `runs/m5/sub_m5zoom` (not submitted).
- Checked on a synthetic M5 run dir (same file names and record formats; CPU): select, reuse of M6 pairs, eval with the 2B pass kept, verify, export (valid file). Tests: 66 passed, 3 skipped. Not run on real M5 caches (they are on the RunPod volume).
- Pairs to score (top-10) for the 2B: ucc 15,000, PAB2026 19,780, the two holdouts ~7,640 each (764 queries); the 8B needs ~60% of these (M6 did the unsure 40%).

## 2026-12-27 - M5 + zoom from scratch: Colab A100 notebook
- Why: the RunPod runner (`scripts/runpod_m5_zoom.sh`) needs the M5 caches on the RunPod volume; the user wants to run on Colab A100 instead, so M5 is rebuilt end to end there.
- `notebooks/m5_zoom_colab.ipynb` (local, `notebooks/` is ignored; copy at `/data/hieu/hw/m5_zoom_colab.ipynb`). Same commands as the runner:
  - M5 rebuild: `m5_gpu.py` m2sims, `embed_qwen3vl.py`, pool (top-50), check, 8B score; `eval_m5.py sweep` (8B only), `m5_gpu.py top`, 2B on the top-10, `eval_m5.py sweep --refine rr2`, export `sub_m5`.
  - Zoom: `second_look.py select --frac 1 --pool all` (+ holdout `ucc@h`), 8B and 2B at `768u`; `eval --rr2 keep`; `verify` on `ucc@h`; export `sub_m5zoom`.
- Resumable on Drive (`MyDrive/cvaicity_m5`). The rebuilt M5 can be checked against the submitted file if it is copied to `ref_m5/answer.txt`.
- Before submitting: the PAB2026 rank-1 change share must be close to the ucc-1f share (M6 lesson).
- Needs branch `feat/m5-zoom` pushed with the `--pool` / `--rr2` changes to `second_look.py`. Not run yet.
- Work: 8B ~225k pairs, 2B ~77k pairs, Qwen embedding of ~42k images.

## 2026-12-27 - Server: M5_zoom = 96.54 mAP (new best, +0.37 over M5 96.17)
- Run on the local A40 (GPU 4), `/data/hieu/hw/m5_run`: M5 rebuilt from scratch, then upscaled views (`768u`) of every query's top-10 scored by the 8B and the 2B. Same commands as `scripts/runpod_m5_zoom.sh`; code snapshot of `feat/m5-zoom`.
- The rebuilt M5 is not the submitted M5. Pool weight is the same (Qwen 0.4); ucc half B after the 8B is 83.81 vs 83.78. But the config picked on half A is w 0.7 / 2B 0.2 / price temp 0.15, margin 1.5, vs w 0.9 / 2B 0.5. So the server delta mixes the config difference and the zoom.
- Zoom weights picked on ucc-1f half A: up8 1.0, up2 0.5, M5's 2B pass kept. ucc-1f half B: +0.48 [-0.05, +1.09] (8B alone +0.37, 2B alone +0.20). Rank-1 changed on 2.5 % of ucc-1f queries vs 3.1 % on PAB2026.
- Submitted at the user's request although the CI touches 0. Server **M5_zoom: mAP 96.54 / R@1 94.24 / R@5 99.14 / R@10 99.49**, vs M5 96.17 / 93.88 / 98.89 / 99.44.
- Other server rows seen: M5_keep1280 95.78, M4_deep_K50 94.29 (vs M4_zoom 93.80). Quota after this: today 3, total 25.
- Cost on the A40: 8B ~40 pairs/s at 768 on ucc, ~20 on PAB2026, ~4-7 on upscaled views; whole run ~5.5 h. Holdout (`ucc@h`) verify still running.

## 2026-12-27 - Server: M5_zoom = 96.54 (new best), M5 rebuilt from scratch + upscaled views, local A40
- Run: `/data/hieu/hw/m5_run` (code snapshot of `feat/m5-zoom` incl. its uncommitted `second_look.py` changes, `run_m5_zoom.sh`, logs), GPU 4, 16:45-22:31. Same commands as `scripts/runpod_m5_zoom.sh`, but M5 rebuilt from scratch (no RunPod caches).
- Throughput on A40: Qwen3-VL-Embedding-8B 28 img/s (ucc) / 11.5 img/s (PAB2026). 8B reranker: 40 pairs/s (ucc), 20 pairs/s (PAB2026), ~7.5 pairs/s on 768u views. 2B on 768u views: ~8 pairs/s, run in parallel with the 8B on the same GPU.
- Rebuilt M5 is close but not identical to the submitted one: pool w_qwen 0.4 (same), but `w` 0.7 (orig 0.9), 2B refine 0.2 (orig 0.5), price temp 0.15 / margin 1.5. The picks are near-ties on half A (`w` 0.7 vs 0.9: 82.51 vs 82.43). ucc half B 89.78 (orig 88.97). The submitted M5 config/answer were not available to pin it.
- Zoom picked on ucc-1f half A: refine `{"rr2": 0.2, "up8": 1.0, "up2": 0.5}`. ucc-1f half B +0.48 [-0.05, +1.09]. Holdout ucc@h (764 unused videos): +0.56 [+0.07, +1.12], 13 better / 4 worse. Rank-1 changed vs M5: ucc-1f 2.5 %, PAB2026 3.1 % (61/1978), so no M6-like shift.
- Submitted `sub_m5zoom` as **M5_zoom**: **mAP 96.54 / R@1 94.24 / R@5 99.14 / R@10 99.49** vs M5 96.17 / 93.88 / 98.89 / 99.44 (+0.37 mAP). The server delta mixes the zoom views and the rebuilt-M5 config differences.
- Duplicate submission (my error). The same file was submitted twice by this Claude session: 14:14Z (21:14 Vietnam time) and 14:31Z (21:31). The 14:14Z one came from a parallel branch of the same session, triggered by a background-task notification: it exported `runs/m5/sub_m5zoom_early` from the early ucc config and submitted it. The main branch did not see it and submitted `sub_m5zoom` 17 min later. The two answer.txt files are byte-identical, so one quota was wasted. Rule: run `submit_eval.py --scores` and check for an identical earlier entry before every submission. The machine clock is UTC+8.
- Also on the server: `M4_deep_K50` = 94.29 (2026-12-26, from another session).

## 2026-12-27 - M5_zoom rank-1 errors on ucc: what is left
- Script: `/data/hieu/hw/m5_run/analysis/errors.py`; output `errors.json` in the same folder. Uses the submitted M5_zoom config, ucc-1f + holdout ucc@h. In ucc each image has its own caption, so the query is compared with the caption of the wrongly picked image.
- 87 rank-1 errors: ucc-1f 67/1500, holdout 20/764. The GT is in the top-5 for 58 of them. None picks a frame of the same video. 18 pick another video of the same class.
- The wrong pick is a look-alike scene: word Jaccard with the query has median 0.35, vs 0.20 for random caption pairs.
- 39/87 (45 %): the colour words of the wrong pick's caption differ from the query's, e.g. "the other in a dark shirt" vs "white shirt". The reranker misses single-attribute mismatches (who wears what).
- 32/87: the query has no clothing words (generic scene). Its share among errors is about the same as among all queries (39 %), so these are partly ambiguous captions with little to gain.
- Queries with digits (time stamps, text) are under-represented among errors: 15 % vs 38 %. On-screen text is not the problem.
- Heuristic counts on machine-written captions, small sample.
- Next (proposed, own method): first measure whether the 8B / 2B already reject single-attribute caption edits on ucc images (zero-shot probe). Only if they do not, train an attribute-sensitive scorer with minimal-edit caption negatives on the synthetic train set, and add it like the zoom views (picked on ucc-1f A, checked on the holdout).

## 2026-12-27 - Claim verification on top of M5_zoom (own method, inference only): offline loss
- `scripts/claim_verify.py`: Qwen3-8B (vLLM) splits each query into ~5.5 checkable statements (one per person or element); the 8B reranker scores each statement on the query's M5_zoom top-5 (768 px); per candidate, statements are combined with weights by their spread over the 5 candidates ("contrast") or a plain mean; added to M5_zoom as one more refine weight. Report: `results/claim_verify_ucc_2026-12-27.md`.
- ucc-1f: every weight lowers half-A mAP; the least bad, contrast 0.25: half B -0.07 [-0.33, +0.13], 1.5-2.0 cost -0.6 to -1.0. Holdout ucc@h: -0.33 [-0.65, -0.07] (1 better, 6 worse). `eval` picks among non-zero weights only (offline, weight 0 = M5_zoom was better).
- Cost on GPU 4: claims ~3 min (vLLM); 8B on statement pairs 26 pairs/s (ucc), 9.8 pairs/s (PAB2026). Two 8B processes on one GPU were slower in total than one.

## 2026-12-28 - Server: M5zoom_claims = 96.74 (new best) although ucc and the holdout predicted a loss
- The user asked to submit anyway. Config = the half-A pick among non-zero weights: contrast, cl weight 0.25, on top of M5_zoom.
- PAB2026 claim scoring: 50,140 pairs, 85.6 min at 9.8 pairs/s on GPU 4. Rank-1 changed vs M5_zoom on 21/1978 (1.1 %; ucc-1f 0.7 %). Checked the server list first: no duplicate.
- Server: **mAP 96.74 / R@1 94.59 / R@5 99.19 / R@10 99.49** vs M5_zoom 96.54 / 94.24 / 99.14 / 99.49. That is +0.20 mAP, about +7 queries at rank 1.
- Offline it was -0.07 [-0.33, +0.13] on ucc-1f half B and -0.33 [-0.65, -0.07] on the holdout. ucc disagrees with the server in the other direction this time; M6 was the opposite case (ucc +, server -).
- Reading: on 21 changed queries a +0.2 can be luck of the test set. ucc captions are almost all "The image shows ...", while PAB2026 queries are written differently; the per-statement check may suit the PAB2026 wording better. Not proven.
- Lesson: for small, low-change edits (<~1-3 % rank-1 changes), neither ucc-1f nor the holdout predicts the server sign reliably.

## 2026-12-28 - feat/m5-zoom merged into main; docs/method.md updated to the M5 line
- Merge commit on main: M5 code (Quy's branch), M5 + zoom, claim verification, local run scripts. Only WORKLOG.md conflicted; both sides kept. The claims entry that a failed command had not written was added.
- Tests on the merged tree: 66 passed, 3 skipped. The auto-merged `src/rerank/qwen_reranker.py` (upscale option from M5 + main's changes) imports for person_zoom, deep_rerank, claim_verify, m5_gpu, second_look.
- `docs/method.md`:
  - now leads with M5 + zoom + claims (96.74) and the ucc-1f / holdout protocol;
  - M6 and keep1280 added to "Tried, did not help";
  - deep reranking marked as M4-era (94.29, superseded by the hybrid pool).
- Secret scan of everything merged:
  - no env/credential files, no `.env` values, no tokens or Drive links added;
  - pre-existing on main since 2026-12-08: PAB2026 test-file Drive ids in 4 scripts (colab_exp2b_real_test.py, colab_l4_preflight_check.py, kaggle_exp2_exp3_audit.py, pab2026_e2e.sh).

## 2026-12-27 - Literature review checked; matching rules of the #1 and #3 teams do not beat ours
- Report: `results/literature_review_check_2026-12-27.md` (sources read, table, limits).
- Rule (Track 4 FAQ 1): the test set may not be used for validation, even without labels, and its outputs may not be used to choose models, thresholds, ensembles or post-processing. So do not add PAB2026 images as distractors to an offline test, and do not compare disagreement rates on PAB2026 before submitting (the lesson written in the M6 entry). `sub_m6_m5first` was designed after seeing server scores: do not submit it.
- Matching test on ucc with the 2B scores (384 px), settings picked on half A, half B mAP: ours 77.73, #1's greedy rule 76.71, #3's rule 76.28-76.75; one-frame ucc: ours 85.79, #1 84.72, #3 85.58-85.78. Rules out replacing CH-SIA. Not tested with the 8B scores or the price step.
- The #3 team scores 98.35 with the same zero-shot 8B reranker as M5. With matching ruled out, the likely differences are its three late-interaction retrievers and its instruction (inference, not tested).
- The #1 team's final weights give the zero-shot 8B 0.0 and a fine-tuned InternVL3.5-30B 0.7.
- Proposed, not decided: a rule-compliant offline test (one-frame ucc plus public real distractors; a 36,773-image held-out set from PAB train), then Ops-ColQwen3-4B as an extra first-stage score (`scripts/stage1_colqwen.py`, parked since 2026-12-26) and the #3 instruction, one at a time.

## 2026-12-27 - New real dev set: Ops-ColQwen3-4B helps the first stage (+2.1 mAP before reranking)

- Why: Track 4 rules forbid using the test set for any choice, so M7 choices are made on a new dev set (`scripts/build_real_dev.py`): 1,064 ucc queries (one frame per video) + 1,000 COCO val2017 person queries, 36,000-image gallery (COCO train2017 people as distractors), long side <= 320 px.
- Current first stage (0.6 M2 + 0.4 Qwen3-VL-Embedding-8B) on all dev: mAP 81.8, R@1 76.0, R@10 92.1, R@50 96.5 (ucc 91.7 / 87.6 / 98.3 / 99.9; COCO 71.2 / 63.6 / 85.5 / 92.8). Ops alone: 75.8 mAP@all.
- Adding Ops (whole-gallery MaxSim, `scripts/ops_dense.py`; weights picked on half A, reported on half B, bootstrap 95 % CI; `scripts/m7_ops_eval.py`):

| half B | current | with Ops | delta |
|---|---|---|---|
| all (1,032) | 81.27 | 83.32 (M2 .3, Qwen .3, Ops .4) | +2.05 [+1.14, +2.94] |
| ucc (542) | 91.55 | 93.01 | +1.47 [+0.21, +2.77] |
| COCO (490) | 69.91 | 71.75 | +1.84 [+0.37, +3.36] |

- Re-weighting M2/Qwen without Ops changes nothing (81.29). The gain after the 8B reranker is not known yet; reranking of dev (two prompts, 52,801 pairs each) is running on a Colab L4.
- Dev embeddings used the 8-bit Qwen model (T4). Colab notes: a VM whose kernel is idle was lost after ~20 min even with a busy GPU, so jobs now run under an attached cell; T4 reports bf16 as supported but only emulates it (fixed in `stage1_colqwen.py`); `m5_gpu.py` imports AutoProcessor before forking workers (torchao initialises CUDA on import).

## 2026-12-27 - Ops-ColQwen dropped: no gain once the 8B reranker runs (dev)

- 8B reranker (current prompt, bf16, 768 px, top 20 of two lists = 52,801 pairs) + CH-SIA on all dev, choice on half A, report on half B (`scripts/m7_eval.py sweep --k 20`; no 2B step):

| half B mAP@10 | ucc | COCO |
|---|---|---|
| first stage only | 91.18 | 69.36 |
| current method | 97.96 | 77.45 |
| + Ops in first stage (best on A) | 98.03, +0.06 [-0.69, +0.75] | 76.67, -0.78 [-1.90, +0.29] |

- Rules out: Ops-ColQwen as the next step (its +2.1 mAP first-stage gain is already recovered by the reranker). Its PAB2026 run was stopped.
- ucc dev is near its ceiling (98), while PAB2026 is at 96.17, so small ucc gains are not evidence for the test set.
- Next: stricter prompt (running), then Pixtral-12B zero-shot on the top 10 (`scripts/pixtral_rerank.py`).

## 2026-12-27 - Stricter reranker prompt (#3 team) gives no gain (dev); enlarged images tested next

- Same dev setup, prompt from `scripts/m7_instruct.txt`, 52,801 pairs. Best mix on half A = 0.75 current + 0.25 strict, w 0.8. Half B vs current method: ucc +0.25 [+0.00, +0.60], COCO -0.00 [-0.62, +0.64]. The same ucc gain comes from w 0.8 without the new prompt, so the prompt is dropped. Output: `runs/m7/sweep_rr8s.txt`.
- Pixtral-12B zero-shot, 40-query trial (top 10, 8-bit): rank-1 correct 11/21 ucc and 7/17 COCO vs 20/21 and 14/17 for the 8B reranker. Weak alone; full dev run follows at low priority.
- Next test: the 8B reranker on enlarged images (long side 768) for the 40 % least sure queries (`scripts/m7_up.py`). It helped in both M6 offline tests but was never submitted on its own.
- Colab: the free T4 was taken back after ~4 h, losing half of the PAB2026 embeddings; `embed_qwen3vl.py` now writes partial files.

## 2026-12-27 - Enlarged images for unsure queries: small gain on dev, chosen for the next submission

- 8B reranker again with images scaled up to 768 px, top 10 of the 40 % least sure queries (826 queries, 8,260 pairs), score added with weight w (`scripts/m7_up.py`, `runs/m7/eval_up.txt`; no 2B step). w = 0.5 picked on half A.

| half B mAP@10 | before | after | delta |
|---|---|---|---|
| ucc | 97.96 | 98.14 | +0.18 [-0.38, +0.74] |
| COCO | 77.45 | 77.91 | +0.47 [-0.46, +1.42] |
| both | | | +0.32 [-0.19, +0.84] |

- Not significant on half B alone (all queries, including the half used to pick w: COCO +1.38 [+0.64, +2.13], ucc +0.15 [-0.16, +0.47]). The M6 tests also gave gains (96.61 -> 96.90 one-frame ucc, 97.28 -> 97.99 new videos).
- Decision, fixed before any PAB2026 score was seen: run M5 unchanged on PAB2026 and add only this step with w = 0.5; one submission. Expected gain a few tenths of a point.
- PAB2026 first stage was recomputed (M2 fp16, Qwen embedding 8-bit on T4), so the shortlist can differ slightly from the submitted M5.

## 2026-12-28 - Server: M5_zoom = 96.54 mAP (new best, hieuclc); keep-1280 px = 95.78

| Submission | mAP | R@1 | R@5 | R@10 |
|---|---|---|---|---|
| M5_8B_2B_price | 96.17 | 93.88 | 98.89 | 99.44 |
| M5_keep1280 (27 Dec 17:25) | 95.78 | 93.23 | 98.69 | 99.44 |
| **M5_zoom (27 Dec 21:14, sent again 21:31, same score)** | **96.54** | **94.24** | **99.14** | **99.49** |

- Code and plan: `origin/feat/m5-zoom`. Top 10 of every query scored again on enlarged images by the 8B and the 2B, M5 otherwise unchanged. The branch says "not run yet": the chosen weights, the ucc report and the score files are not in git or on HF.
- The M7 "enlarged images" run (8B only, 40 % of queries) is a smaller version of the same idea, so it will not be submitted. This replaces the 27 Dec decision.
- keep-1280 is presumably proposal 1 of `origin/feat/m5-hybrid-8b-sinkhorn` (`thinking/design_notes_vi.md` 8.1); not documented in git. It lost 0.39.
- From the same notes: the 1,978 test images are 989 before/after pairs, so each query has one same-video rival. The M7 dev set has one frame per ucc video, so it does not test that case.
- Next (proposed): `ucc-2f` (one rival per query) as dev set, then a side-by-side comparison of the top 2 for unsure queries, on top of M5_zoom.

## 2026-12-28 - Plan: dev set with one same-video rival per query (`twin`)

- Why: every test query has one rival image from the same video (published dataset design); our `ucc-1f` and `dev` sets have none and ranked M6 above M5, the server did not. Idea from Quy's design notes (section 8.2).
- `scripts/build_twin_dev.py`: the two least similar frames of each of the 1,064 ucc videos = 2,128 queries / images, own captions. Pairs fixed before any scoring. 27% of the pairs are near-duplicates (thumbnail similarity > 0.95), reported separately.
- Rules set before seeing scores: (1) the set is trusted for later choices only if it ranks a rebuilt M6 below M5; (2) a new step is used only if its gain on half B of the videos has a 95% CI above 0.
- First candidate: `scripts/side_by_side.py`, Qwen3-VL-8B-Instruct sees the best two images together, asked twice with swapped order, added before matching. Evaluation: `scripts/twin_eval.py`. No PAB2026 data involved.

## 2026-12-28 - Side-by-side comparison of the best two images: no gain, not used

- `twin` (2,128 queries, one same-video rival each): first stage 85.04 mAP, + 8B 91.46, + matching 95.64, + 2B pass = M5 **95.83** (R@1 93.66; server 96.17 / 93.88). Rank 1 is the rival for 2.54% of queries.
- Qwen3-VL-8B-Instruct, both images in one prompt, both orders averaged, enlarged to 768 px: right on 78.8% of the 2,026 pairs that hold the answer; the M5 score order is right on 91.4%. It often prefers the image shown first.
- Added to M5 (weight from half A): half B -0.09 [-0.42, +0.19] on all queries, -0.09 [-0.42, +0.23] on the 30% least sure. Rule was CI above 0, so it is dropped. Not submitted.
- 5 pairs of ucc videos are the same video under two names (~1% of queries); left in, all methods are affected equally.
- Scores: `runs/twin/`. Still running: enlarged images and the M6 check that decides whether `twin` is trusted.

## 2026-12-28 - `twin` fails its trust check: it ranks M6 above M5

- Rule set beforehand: `twin` is trusted only if it ranks a rebuilt M6 below M5, as the server did (96.02 vs 96.17). Result on half B: M6 **+0.85 [+0.20, +1.55]** over M5 (all: +0.50 [+0.04, +0.98]). Failed, so no step is chosen with it.
- Rules out: the missing same-video rival is not the main reason our dev sets misjudge M6 (Quy's section 8.2 hypothesis). Reverse captioning is the part that gains (+0.61 [+0.14, +1.14] on half B alone). Untested guess: ucc captions are plain model-written text, which flatters a captioning model.
- Enlarged images (8B, 40% least sure, weight 0.5): half A -0.26, half B +0.59, all +0.17 [-0.12, +0.47]. The set cannot resolve effects of 0.2-0.4 mAP, the size of the zoom gain on the server (+0.37).
- `M5 + 0.25 up8 + 0.5 cap` is the best row (half B +1.03) but is NOT submitted: chosen on a set that failed its check, and it is close to M6.
- PAB2026 fallback scoring stopped at 49,050 of 98,900 pairs (resumable, `runs/m7pab/rr8_pab2026.jsonl`): no new step needs it. L4 released, 179 compute units left on that account.
- Best result stays M5_zoom, 96.54. Full table: `runs/twin/eval.txt`.

## 2026-12-29 - Report v1.4 written, reviewed and rewritten

- New folder `docs/drafts/v1.4/` (v1.3 untouched): `ortho_cas.pdf`, 11 pages with appendix. Headline stays M5_zoom, **96.54** mAP. The statement check (96.74) is reported but not claimed, because it lost on ucc-1f and the holdout. `docs/method.md` still leads with 96.74.
- Main claim: synthetic training helps the weak SigLIP2 retriever (42.37 -> 78.08) and hurts the released 2B reranker (-0.9 to -1.4 on Test). It rests on one training run.
- Errors of v1.3 corrected: Real val captions are by Qwen2-VL, not human; SSDC and FaLCon citations; the #3 team uses a zero-shot 8B reranker, not a "29B VLM"; one-to-one matching and DoRA are not new; validation does not rank every system like Test.
- Review with four reviewers, all findings and their status: `docs/drafts/v1.4/review/PAPER_CHECK_REPORT.md` (Chinese: `_CN.md`).
- User feedback: the writing was bad. Abstract to conclusion rewritten, results unchanged. The reviewers have not seen the new text.
- Figure 1: artwork by Gemini, labels and photos added by `figures/make_overview.py`. Real dataset photos at the user's request (2025 test set and UCF-Crime). Check the data terms before pushing or sharing the PDF or `figures/` (the repo is public).
- Open: four-view frozen SigLIP2 (published 90.89 vs our 42.37) never run; trained reranker saw 384 px but was tested at up to 768 px.

## 2026-12-29 - Report v1.4: five writing-score rounds, levelled off at 7.4-7.6 (goal was 9)
- A fresh Gemini Helium reviewer scored each version on eight criteria and was not told the goal. Reviews: `docs/drafts/v1.4/review/writing_score_round1.md` to `round5.md`.

| Round | story | clarity | flow | style | concision | terms | results | captions | overall |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 6 | 7 | 7 | 8 | 6 | 6 | 6 | 7.0 |
| 2 | 8 | 7 | 7 | 6 | 8 | 7 | 8 | 7 | 7 |
| 3 | 8 | 7 | 8 | 8 | 8 | 6 | 8 | 7 | 7.5 |
| 4 | 8 | 7 | 8 | 8 | 8 | 7 | 8 | 7 | 7.5 |
| 5 | 8 | 7 | 8 | 7 | 8 | 8 | 8 | 7 | 7.4 |

- Decision: stop scoring. No category reached 9. The text after round 5 (12 pages) has not been scored.
- Facts corrected against logs and code: the second look (M6) also drops the 2B reranker, and its +1.42 includes the queries used to pick its weights; the 2B enlarged view also changes w (0.7 -> 0.8); the released-model average enters only the KL loss; the full #3 matching rule equals ours on the 2,640-query test (85.78 vs 85.79); released SigLIP2 on the PAB2025 test is 76.89, not 76.90.
- Claim weakened: "4 of 6 small changes moved Test the wrong way" covers only changes predicted with an interval. Heads, 2B matching and K50 gained about 2.5 each on Real val without one, and all helped Test (+0.41 to +1.58). Section 4.4 now says so.

## 2026-12-29 - Report v1.4: main text rewritten by Gemini Neon, checked by Claude

- User direction: the plain-language rewrite (15 pages, about 7,830 words with LaTeX) was "too non technical and lengthy". New target: normal technical register, concise, some "we". Gemini writes, Claude verifies and judges.
- Neon and Helium each wrote a full main text from the same fact base and brief (`docs/drafts/v1.4/writer/`). Chose Neon (clearer story). Helium was too clipped and shifted some claims.
- One revision round: 17 factual or strength corrections plus prose notes (`writer/feedback_neon_1.md`), then 11 small wording fixes by Claude directly in `ortho_cas.tex`, so `writer/neon.tex` is not identical to the final text.
- Final: 12 pages, about 4,700 words with LaTeX. All numbers, tables, equations, citations and labels match the fact base (script comparison). No quick_check findings.
- New figures kept: task examples, matching example, gain per step, error cases. Overview stage 2 redrawn (both rerankers run at both sizes). Old Table 2 moved to Appendix B.
- Review of the rejected plain version, after rebuttal: 8.3/10; the reviewer conceded 5 of 8 objections and 3 partly (`review/writing_score_round6.md`). The final text has not been scored.

## 2026-12-29 - v1.4 source pushed to the public repo; photo figures and compiled PDF stay local
- Pushed `docs/drafts/v1.4/` without compiled or photo artifacts: `ortho_cas.tex`, `ortho_cas.bib`, the three figure generators (`make_photos.py`, `make_overview.py`, `make_figures.py`), the Gemini input `overview_gen/final_notext.png` + `prompts.md`, and all review/writer notes.
- Left local (user decision): `icml2026.bst`/`icml2026.sty`, `ortho_cas.pdf`, all six `figures/*.pdf`, and the unused Gemini candidates (`candidate_1-4.png`, `final.png`). The figure PDFs embed real dataset photos (2025 test set, UCC) and the data terms for a public repo are not checked; `.tex` + generators + gated `data/` rebuild every figure.
- Also pushed: the M7 dev-set scripts (`build_real_dev.py`, `build_twin_dev.py`, `m7.py`, `m7_eval.py`, `m7_ops_eval.py`, `m7_up.py`, `m7_instruct.txt`, `ops_dense.py`, `pixtral_rerank.py`, `side_by_side.py`, `twin_eval.py`, `colab_m7.sh`) and `results/literature_review_check_2026-12-27.md`, which earlier worklog entries reference.
