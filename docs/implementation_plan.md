# ORTHO-CAS — Detailed Step-by-Step Implementation Plan

**Project:** AI City Challenge 2026 Track 4 — Sim2Real Text-Based Person Anomaly Search (PAB2026)  
**Course:** COMP3040/5030 Computer Vision (Fall 2026, VinUniversity)  
**Team (4):** Do Nhu Trong · Le Tang Phu Quy · Ngo Duy Hieu · Nguyen Lam Tung  
**Window:** Dec 7, 2026 → Jan 9, 2027 (Proposal: **Dec 10** · Progress Report: **Dec 19** · Presentation: **Jan 5** · Final Report: **Jan 9**)

---

## 1. Compute, Storage & Persistence Topology

Verified resources (`2026-12-07`): **Colab Pro (`599.23` compute units)** via `colab` / `colab-dispatch` CLI + **Apple Mac mini M4 (16 GB RAM, local)**.

| Tier | Hardware | Primary Role | Budget / Guardrails |
| :--- | :--- | :--- | :--- |
| **Local** | Mac mini M4 (16 GB, MPS) | Code dev, unit tests, metadata/core-set indexing, FP16 search (`<1 ms/q`), QB-Norm/DSL, Platt calibration, `CH-SIA` CPU solver, plots | Zero-swap (`bs<=16` text-only); never encode 36.7k+ images locally |
| **Colab Primary** | `--gpu L4` (24 GB, native BF16) | `WiSE-Ortho-DoRA` training (`M1`, `M2`), 36.7k gallery re-encoding (~12–15 min), routed `Qwen3-VL-Reranker-2B` (~8 min) | Default GPU tier (~2 CU/hr); always `colab stop -s <name>` immediately after job |
| **Colab Burst** | `--gpu A100` (40 GB, native BF16) | 200k core-set frozen image encoding for counterfactual mining (~25 min), large-batch final `M2` run if needed, optional 8B upper-bound ablation | Use strictly for high-throughput steps (~11–13 CU/hr); verify VRAM < 36 GB (40 GB cap, not 80 GB) |

**Persistence & I/O Rules (`colab-gpu`):**
1. **Never train over Google Drive FUSE (`drivemount`).** Pack the curated 200k core-set and `val_syn_18x` as monolithic `.tar` (WebDataset) shards on Drive / private Hugging Face Dataset repo; copy and unpack once to `/content/data/` (local NVMe) per session.
2. **Mirror every training run to Hugging Face Hub**, into its own folder of the shared public team repo [`tungnguyenlam/cvaicity-models`](https://huggingface.co/tungnguyenlam/cvaicity-models) (`--hub-repo tungnguyenlam/cvaicity-models --hub-subdir <model>`). It auto-pushes checkpoints (DoRA weights, projection heads, optimizer/scheduler, epoch/step, RNG), `metrics.jsonl` and `config.yaml` every 250 steps, so Colab disconnects resume cleanly with `--resume`. Shared models are listed in `configs/hf_models.yaml`, and teammates fetch them with `python scripts/hf_models.py pull <model>`.
3. **One-shot vs. Managed:** Use `colab-dispatch --gpu L4 --script ...` for unattended training/inference jobs; use `colab new -s ...` only for interactive debugging and always tear down with `colab stop -s ...`.

---

## 2. Three-Tier Evaluation Strategy (Closing the Sim2Real Gap)

Every model milestone (`B0 → B1 → M1 → M2 → M3 → M4`) is evaluated under **both** **Streaming-Safe** (per-query independent + QB-Norm) and **Batch-Injective** (`CH-SIA`) protocols across three tiers:

| Tier | Split | Size | GT Available | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| **Tier 1 (Dev/Calib)** | `val_syn_18x` (held-out shards `70..74`, **0 prompt-slot overlap** with train `0..69`) | 1,000 Q × 18,600 G (`18.6:1`) | Yes (synthetic) | Tune fusion weights, $\beta$, $\lambda_{1,2}$, routing quantiles $\tau$, Platt calibration |
| **Tier 2 (Real Gate)** | `PAB2025_test` (from `Shuyu-XJTU/CMP` OneDrive) | Real CCTV benchmark | **Yes (real)** | **Primary Sim2Real Go/No-Go gate** — prevents synthetic overfitting (SMART Lab trap) |
| **Tier 3 (Official)** | `PAB2026_test` (`name-masked_test-set`) | 1,978 Q × 36,773 G | Eval server | Official leaderboard mAP/R@k via `answer.zip` (`answer.txt`: Top-10 per line matching `query_index.txt`) |

Logged per run: `mAP`, `R@1`, `R@5`, `R@10`, `R@12`, `peak_vram_gb`, `gpu_hours`, `ms_per_query`, `index_mb`, `top1_collision_pct`.

---

## 3. Target Repository Architecture & Data Contracts

Replace ad-hoc `scripts/` duplication with clean `src/` modules and thin CLI entrypoints:

```text
src/
├── paths.py                   # Env-aware paths (Mac, Colab NVMe, HF cache, runs/)
├── data/
│   ├── coreset.py             # Scan 75 JSONLs -> 200k Action×Scene core-set + val_syn_18x (slot-disjoint)
│   ├── pack_tar.py            # Stream 75 zips -> pack WebDataset .tar shards (train + val) -> Drive/HF
│   ├── counterfactuals.py     # Offline visual NN mining (cos>=0.75, diff action, top-3/anchor)
│   ├── dataset.py             # PyTorch Dataset + mild CCTV blur/JPEG/crop augmentations (no paraphrase/watermark)
│   └── pab2025.py             # Loader for PAB2025 real test set (Tier 2 gate)
├── models/
│   ├── siglip2_wrapper.py     # Frozen SigLIP2-SO400M-384 + clean pooling & FP16/BF16 helpers
│   ├── wise_ortho_dora.py     # DoRA (r=16) + z_app / Gram-Schmidt z_act + WiSE-FT gate beta + alpha(T)
│   └── losses.py              # L_app (masked counterfactuals) + lambda1*L_act + lambda2*L_KL(p_theta || p_frozen)
├── retrieval/
│   ├── encode.py              # Batched image/text encoder with checkpointing & resumable .npy export
│   ├── long_query.py          # sentence_window_score_mean_max (0.7*mean+0.3*max) & sliding_head_tail_75_25
│   ├── hubness.py             # Streaming QB-Norm (CSLS/DIS) & Batch Dual-Softmax (DSL)
│   └── search.py              # Chunked FP16 matmul search + Top-K candidate extractor
├── rerank/
│   ├── router.py              # Batch-quantile margin + z_app/z_act Top-5 disagreement + collision/>64-tok guard
│   ├── qwen_reranker.py       # Resumable Qwen3-VL-Reranker-2B BF16 scorer (JSONL per-query cache)
│   └── pass2b_duel.py         # Optional ablation: low-margin bottom-5% tie-break only
├── assignment/
│   ├── calibration.py         # Per-source Platt scaling fit on val_syn_18x
│   └── chsia.py               # Entropy-weighted Soft-Injective Assignment (LAP / min-cost flow)
└── eval/
    ├── metrics.py             # Unified mAP, R@1/5/10/12, collision stats, margin quantiles
    ├── submission.py          # Export & validate answer.txt / answer.zip against query_index.txt
    ├── error_taxonomy.py      # Failure breakdown (wrong action, normal<->anomaly, truncation, change type)
    └── pareto.py              # Generate mAP vs VRAM/FLOPs/latency tables & plots
```

**Shared Run Artifact Contract (`runs/<run_id>/`):**
- `config.yaml` — frozen hyperparameters + git commit SHA
- `gallery_embs.npy` (`float16`, `[N_g, D]`, L2-norm) + `gallery_ids.json`
- `candidates_topK.json` — list of `{query_idx, query_id, margin, subspace_disagree, truncated, routed, candidates: [{gallery_idx, gallery_id, s1_score, s2_score}]}`
- `metrics.json` — `{streaming: {...}, batch: {...}, hardware: {peak_vram_gb, gpu_hours, ms_per_query, index_mb}}`
- `answer.txt` / `answer.zip` — strictly `1,978` lines × `10` gallery IDs matching `query_index.txt`

---

## 4. Phase-by-Phase Execution Plan & Go/No-Go Gates

### Phase 0 — Proposal Freeze & Pre-Flight Checks (Dec 7–10)
1. **Repo housekeeping:** Update `requirements.txt` (`transformers`, `peft`, `scipy`, `accelerate`, `pillow`, `qwen-vl-utils`, `webdataset`); fix `README.md` citation (`arXiv:2412.00692` → `arXiv:2411.17776`).
2. **Submit Proposal (Dec 10):** Polish & export `docs/proposal_ortho_cas.pdf`.
3. **Pre-Flight Check A (`Exp 2D`, local — COMPLETED):** Verified `QB-Norm` (streaming), `Dual-Softmax` (batch), and `CH-SIA` CPU solver on cached `imgs_0` + `real_gallery_siglip2_embs.npy` (`runs/exp2_siglip2_audit/exp2d_hubness_and_chsia.json`):
   - **Synthetic 3k:** Streaming `B1 + QB_CSLS(k=10, a=0.5)` lifts `R@1: 79.0% → 86.8%` (**+7.8 pp**), `mAP: 86.1% → 91.8%`; adding `CH-SIA` reaches `R@1=89.0% / mAP=92.95%` (`64 ms` CPU, `0%` collision).
   - **Real PAB2026 (`36.7k × 1,978`):** `B1_sent_window` raises collisions `30.18% → 34.83%`, which streaming `QB_CSLS(a=0.5)` cuts to `23.46%` and batch `DSL(t=0.02)` cuts to `9.45%`; `CH-SIA` resolves 100% of collisions in `1.18–1.29 s` CPU. **Caveat:** `QB_CSLS`/`DSL` flip 38–58% of real Top-1s → MUST sweep `alpha ∈ {0.2, 0.3, 0.5}` & `t ∈ {0.02, 0.05}` on labeled `PAB2025` / `PAB2026` eval server before locking defaults.
4. **Pre-Flight Check B (Eval Server + PAB2025):**
   - Implement `src/eval/submission.py`, generate `B0` `answer.zip` from existing `runs/exp2_siglip2_audit/real_test_top12_candidates.json`, and **submit `B0` to the AI City 2026 eval server** to verify format & baseline (`~90.89%` mAP expected).
   - Download `PAB2025` real test set from `Shuyu-XJTU/CMP` and run `B0` on it to establish Tier-2 real baseline.
5. **Pre-Flight Check C (Colab L4, ~25 min):**
   - Run `Qwen3-VL-Reranker-2B` (BF16) on 30 hardest routed queries from `real_test_top12_candidates.json`; visually inspect Top-1 flips on real CCTV crops + `narrative`/`order2` perturbations.
   - Run 1-step forward/backward VRAM & throughput benchmark for `SigLIP2-SO400M + DoRA(r=16) + 2 heads + KL loss` on Colab L4 (24 GB) to lock batch size & grad accumulation before coding full training.

> **Gate 0 (Dec 10):** Proposal submitted; `B0` score verified on `PAB2025` and `PAB2026` eval server; L4 training VRAM confirmed ≤ 20 GB (`0 NaN`).

---

### Phase 1 — Core-Set Engineering, Val Split & Clean `B0/B1` (Dec 10–13)
1. **Build unified `src/eval/` & `src/retrieval/`:** Implement `B0` (64-tok) and `B1` (`sentence_window_score_mean_max` + validated hubness method from Exp 2D). Run `B0` and `B1` across all 3 tiers (`val_syn_18x` once built, `PAB2025`, `PAB2026`).
2. **Metadata scan across all 75 shards (local/Colab CPU):**
   - Reserve shards `70..74` exclusively for `val_syn_18x`; remove any `(subdir, idx)` prompt slot appearing in `70..74` from train shards `0..69` (**strict zero-leakage split**).
   - Run `src/data/coreset.py`: greedy round-robin Action×Scene stratification on shards `0..69` to select **200k images** (`falling <= 10%`, ~100% unique actions/strata).
   - Sample `val_syn_18x`: `1,000` queries (500 normal / 500 anomaly) × `18,600` gallery images (`18.6:1` distractor ratio).
3. **Pack & Stage Data (Colab CPU/High-RAM → Drive/HF):**
   - Stream each of the 75 `.zip` files once, extract only selected 200k train + 18.6k val images, and pack into ~20 monolithic `.tar` shards (~1 GB each, ~20 GB total). Push to private HF Dataset repo / Drive backup.
4. **Offline Visual Counterfactual Mining (Colab A100, ~25–30 min):**
   - Encode all 200k core-set images + captions once with frozen `SigLIP2-SO400M-384` (BF16, `bs=256`).
   - Save frozen image/text embeddings (`~450 MB` FP16) — reused directly for both **counterfactual mining** and **teacher logits in $\mathcal{L}_{\text{KL}}$** (eliminates running a second frozen teacher forward pass during training, saving ~40% training VRAM & compute!).
   - Mine top-3 visual counterfactuals per anchor (`cos >= 0.75`, `action_neg != action_anchor`, prioritizing same-scene where available) → save `counterfactual_index.parquet`.

> **Gate 1 (Dec 13):** Packed 200k core-set + `val_syn_18x` + `counterfactual_index.parquet` staged on HF/Drive; `B1` beats `B0` on `val_syn_18x` and `PAB2025` (real).

---

### Phase 2 — Pillar 1 Training: `M1` & `M2` (`WiSE-Ortho-DoRA`) (Dec 13–18)
1. **Implement `src/models/wise_ortho_dora.py` & `src/models/losses.py`:**
   - Freeze base `SigLIP2-SO400M-384`; attach DoRA ($r=16, \alpha=32$) to top 6–8 vision & text transformer blocks (~1.5% params).
   - Two lightweight residual heads ($z_{\text{app}}, z_{\text{act}}$) + forward-pass Gram-Schmidt orthogonalization:
     $$\tilde{z}_{\text{act}} = \operatorname{norm}\!\left(z_{\text{act}} - \frac{\langle z_{\text{act}}, z_{\text{app}} \rangle}{\|z_{\text{app}}\|_2^2 + \epsilon} z_{\text{app}}\right)$$
   - Concatenated single-vector retrieval embedding $e = [\sqrt{1-\beta}\,v_0,\;\sqrt{\beta(1-\alpha)}\,z_{\text{app}},\;\sqrt{\beta\alpha}\,\tilde{z}_{\text{act}}]$ with lightweight MLP/scalar gate $\alpha(T)$ conditioned on text features.
   - Asymmetric loss: $\mathcal{L}_{\text{app}}$ (in-batch InfoNCE with mined counterfactuals masked) + $\lambda_1 \mathcal{L}_{\text{act}}$ (margin/contrastive on mined counterfactuals in $\tilde{z}_{\text{act}}$) + $\lambda_2 \mathcal{L}_{\text{KL}}$ (KL distillation against cached frozen SigLIP2 similarity distribution).
   - Augmentations: mild CCTV random resize/blur/JPEG quality `40–85` only (explicitly **no** query paraphrasing, **no** watermarks, **no** naive ID hard-negatives).
2. **Train `M1` (Vanilla DoRA baseline, Colab L4 BF16, ~2–3 hrs):**
   - 2 epochs on 200k core-set (`bs=32 × grad_accum=4 = 128`, cosine LR `1e-4`, warmup 5%, HF Hub checkpoint mirror every 250 steps).
   - Evaluate `M1` on `val_syn_18x` and `PAB2025` (real).
3. **Train `M2` (`WiSE-Ortho-DoRA`, Colab L4 or A100 BF16, ~3–4 hrs):**
   - Same schedule + counterfactual batch sampler (each anchor paired with 1 mined visual counterfactual in-batch).
   - Post-training sweep (zero re-training): WiSE-FT interpolation $\beta \in \{0.2, 0.35, 0.5, 0.65, 0.8\}$ on `val_syn_18x` & `PAB2025`.
   - Re-encode `PAB2026` 36.7k gallery (~12 min on L4) and submit `M2` to eval server.

> **Gate 2 (Dec 18 — Pre-Progress-Report Go/No-Go):**
> - **Pass:** `M2` beats both `B1` and `M1` on **PAB2025 real mAP** (target: +1.5 to +3.0 mAP over `B0`).
> - **Fallback (if `M2` regresses on real domain):** Increase $\lambda_2$ KL weight (`0.5 -> 2.0`), lower $\beta$ (`<=0.3`), reduce vision DoRA depth (top-4 blocks or text+heads only) to protect frozen visual priors; do not spend >2 retries before locking best Stage-1 model for Phase 3.

**Milestone Deliverable — Progress Report (Sat, Dec 19):** Core-set curation stats, `B0 → B1 → M1 → M2` table on `val_syn_18x` + `PAB2025` (+ `PAB2026`), training curves, and remaining Phase 3–5 plan.

---

### Phase 3 — Pillar 2: Batch-Quantile Routed `Qwen3-VL-Reranker-2B` (`M3`) (Dec 20–27)
1. **Implement `src/rerank/router.py`:**
   - Trigger 1: Batch-quantile Stage-1 margin $m_q \le Q_\tau(m)$ ($\tau \in \{0.25, 0.35, 0.45\}$).
   - Trigger 2 (novel): Top-5 Jaccard disagreement between $z_{\text{app}}$ and $\tilde{z}_{\text{act}}$ sub-rankings.
   - Trigger 3: Direct Top-1 collision or query $>64$ tokens with below-median margin.
2. **Implement `src/rerank/qwen_reranker.py`:**
   - BF16 `Qwen/Qwen3-VL-Reranker-2B` on Colab L4 (~5 GB VRAM), Top-$K=12$ candidates per routed query.
   - Resumable JSONL cache keyed by `(query_id, gallery_id)` so reranker scores are computed once and reused across routing/calibration sweeps.
3. **Routing & Fusion Calibration (`val_syn_18x` + `PAB2025`):**
   - Sweep routing budget `20% / 30% / 35% / 50% / 100%` to produce the **mAP vs. Rerank FLOPs** curve.
   - Lock optimal Stage-1/Stage-2 score blend weight (Exp 3 showed pure Reranker `w2a=1.0` or `0.85–0.95` wins; re-verify on real `PAB2025`).
4. **Full `PAB2026` Inference (`M3` Streaming-Safe):**
   - Run routed `Qwen3-VL-Reranker-2B` (~650 queries × 12 = ~7.8k passes, `<10 min` on Colab L4). Submit `M3` (streaming) to `PAB2026` eval server.

> **Gate 3 (Dec 27):** `M3` achieves substantial real-domain mAP gain over `M2` at ≤35% routing budget (<15 min total inference on L4).

---

### Phase 4 — Pillar 3: `CH-SIA`, Full Ablations & Robustness (Dec 28–Jan 2)
1. **Implement `src/assignment/calibration.py` & `src/assignment/chsia.py`:**
   - Fit separate Platt scaling `(a_s1, b_s1)` for unrouted Stage-1 cosine scores and `(a_s2, b_s2)` for routed Stage-2 VLM logits on `val_syn_18x` (zero test leakage).
   - Solve entropy-weighted soft-injective assignment (`CH-SIA`) with slack $\Delta_q = \Delta_0(1 - \hat{H}(p_q))$ on CPU (`<5 s`).
   - Run `M4` (`M3 + CH-SIA`) on `val_syn_18x`, `PAB2025`, and `PAB2026` (submit final `answer.zip`).
2. **Complete Ablation Ladder & Controlled Experiments (strictly time-boxed):**
   - Full table: `B0 → B1 → M1 → M2 → M3 (Streaming) → M4 (Batch)` on `val_syn_18x`, `PAB2025`, `PAB2026`.
   - Component ablations: (a) w/o Gram-Schmidt, (b) w/o counterfactual loss, (c) w/o $\mathcal{L}_{\text{KL}}$, (d) uniform vs. Action×Scene core-set, (e) unweighted SIA vs. entropy-weighted `CH-SIA`, (f) streaming `QB-Norm` vs. batch `DSL`.
   - Optional bonus ablations (only if >2 days ahead of schedule): low-margin Pass-2B tie-break (bottom 5% reranker margin); `PE-Core-L14-336` frozen visual anchor ensemble; `Qwen3-VL-Reranker-8B` (A100) upper-bound reference point for Pareto chart.

---

### Phase 5 — Analysis, Presentation & Final Report (Jan 3–9)
1. **Error Taxonomy & Qualitative Diagnostics (`src/eval/error_taxonomy.py`):**
   - Breakdown by normal vs. anomaly, truncated (`>64 tok`) vs. short, and PAB2026 `change` types (`narrative`, `order2`, `spoken`, `word2`, `all`).
   - Side-by-side failure→fix gallery strips (`B0` miss → `M2` recovery → `M3` rerank → `M4` collision resolution).
2. **Pareto Analysis (`src/eval/pareto.py`):**
   - Publish `mAP vs. Peak VRAM (GB)` and `mAP vs. Rerank FLOPs / Latency` comparing ORTHO-CAS against CMP, LightAIR, GradCO, ActPair, SMART Lab, FaLCon, UIT, Xiilab.
3. **Deliverables:** Final presentation deck (**Tue, Jan 5**) and Final technical report (**Sat, Jan 9**).

---

## 5. Team Workstream Ownership (4 Parallel Tracks)

| Track | Owner (Assign) | Owned Modules | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **Track A — Data & Core-Set** | Member 1 | `src/data/` (`coreset.py`, `pack_tar.py`, `counterfactuals.py`, `pab2025.py`) | 200k `.tar` core-set, slot-disjoint `val_syn_18x`, `PAB2025` loader, counterfactual parquet |
| **Track B — Pillar 1 (`WiSE-Ortho-DoRA`)** | Member 2 | `src/models/`, `src/retrieval/encode.py`, `src/retrieval/long_query.py` | `B0`/`B1` encoders, `M1`/`M2` training + HF Hub mirroring + $\beta/\lambda$ sweeps |
| **Track C — Pillar 2 (Routing & Rerank)** | Member 3 | `src/rerank/` (`router.py`, `qwen_reranker.py`, `pass2b_duel.py`) | Multi-signal router, resumable L4 BF16 2B reranker, routing Pareto curve |
| **Track D — Pillar 3 & Eval Harness** | Member 4 | `src/retrieval/hubness.py`, `src/assignment/`, `src/eval/` | Unified evaluator, `answer.zip` verifier, `QB-Norm`/`DSL`, Platt + `CH-SIA`, Pareto plots |

**Sync Cadence:** Shared `candidates_topK.json` + `metrics.json` contract locked on **Dec 10**; integration freezes on **Dec 17** (for Dec 19 Progress Report) and **Jan 2** (for Jan 5 Presentation).
