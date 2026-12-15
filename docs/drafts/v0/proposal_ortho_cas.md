# ORTHO-CAS: Hardware-Constrained Orthogonal Subspace Adaptation and Uncertainty-Routed Verification for Sim2Real Text-Based Person Anomaly Search

**Course:** COMP3040/5030 Computer Vision — Fall 2026, VinUniversity (Instructor: Hieu Pham)  
**Benchmark:** AI City Challenge 2026 Track 4 (Text-Based Person Anomaly Search, PAB2026)  
**Team:** Do Nhu Trong, Le Tang Phu Quy, Ngo Duy Hieu, Nguyen Lam Tung  
**Date:** December 7, 2026 *(Submission Due: Thu, Dec 10, 2026)*

---

## Abstract

Text-based Person Anomaly Search (TPAS) in AI City Challenge 2026 Track 4 requires retrieving a target pedestrian performing a specific normal or anomalous action from a real-world surveillance gallery of **36,773 images** given **1,978 free-form text queries**, while training exclusively on ~1.02M synthetic diffusion images (Sim2Real). Current top leaderboard solutions rely on 29B-parameter multi-VLM ensembles on A100-80GB/L40-48GB GPUs (~98,900 8B cross-encoder passes) and closed-world batch bipartite matching that violates streaming deployment. Conversely, compact end-to-end TPAS cross-encoders (~230M parameters) cannot scale to 36.7k galleries and drop to 67.25% mAP under Sim2Real transfer.

We propose **ORTHO-CAS**, a three-pillar, streaming-capable framework engineered to train and evaluate within **≤24 GB VRAM** (single Colab L4 / Kaggle T4 + 16 GB Mac mini M4). Informed by six zero-training pilot audits (`Exp 1–3`) conducted directly on PAB2026 shards and the full 36,773-image real test gallery, ORTHO-CAS combines: (1) **`WiSE-Ortho-DoRA`**, a prior-preserving dual-subspace adaptation of `SigLIP2-SO400M-384` using Gram-Schmidt orthogonal appearance–action decoupling, training-free long-query fusion, visual embedding-mined counterfactuals, and an Action×Scene stratified 150k–200k core-set (80.3% data reduction retaining 100% of unique actions and strata); (2) **Batch-Quantile Uncertainty-Routed Micro-VLM Verification** (`Qwen3-VL-Reranker-2B`) triggered by domain-adaptive margin quantiles, subspace disagreement, and hubness collisions (~45–50× lower reranking compute than 29B ensembles); and (3) **`CH-SIA`**, a Platt-calibrated, entropy-weighted soft-injective assignment module evaluated under both streaming and batch protocols.

---

## 1. Problem Formulation & Literature Gap

Given a real-world surveillance gallery $\mathcal{G} = \{I_j\}_{j=1}^{36,773}$ and text queries $\mathcal{Q} = \{T_q\}_{q=1}^{1,978}$ describing both pedestrian appearance and fine-grained behavior (normal or anomalous), TPAS ranks $\mathcal{G}$ for each $T_q$ to maximize **mAP** and **Recall@k (R@1, R@5, R@10)**. Training data comes solely from the synthetic Pedestrian Anomaly Benchmark (PAB; Yang et al., ICCV 2025, `arXiv:2411.17776` — *note: our repo audit corrected a mistaken README citation to `arXiv:2412.00692`, which is Track 1 MCBLT*).

A systematic review of 2023–2026 TPAS literature reveals **three structural gaps** under realistic academic hardware (≤24 GB VRAM):

| Method | Backbone / Scale | Compute Footprint | PAB2025 mAP / R@1 | PAB2026 mAP | Streaming-Safe |
| :--- | :--- | :--- | :---: | :---: | :---: |
| CMP (`2411.17776`) | X-VLM (231M) | 16 GPU-days (4×3090) | 91.66 / 84.93 | 67.25 | Yes |
| LightAIR (`2608.09152`) | X2VLM (233M) | V100 32 GB | 92.20 / 85.49 | — | Yes |
| GradCO (`2610.37267`) | X2VLM (247M) | V100 32 GB | 92.88 / 86.60 | — | Yes |
| SSDC (`2604.23282`) | CMP + LoRA MLLM | 3090 + MLLM | 92.87 / 87.21 | — | Yes |
| Frozen SigLIP2 (`2610.31930`) | SO400M (~0.88B) | **<4 GB / 0 hrs** | — | **90.89** | Yes |
| ActPair (`2608.23503`, #13) | SigLIP2 + Qwen3.5-9B | ~40 GB | 93.97 / 88.62 | 93.66 | Yes |
| SMART Lab (`2610.31930`, #8) | 6×8B LoRA + SigLIP2 | 48–80 GB | — | 94.78 | Yes |
| FaLCon (`2608.09474`, #7) | CLIP + 8B Experts | 48–80 GB | — | 95.41 | Yes |
| UIT (`aiclub-uit`, #2) | 29B ColVLM + 8B | A100-80G + L40-48G | 98.64 / 97.47 | 98.35 | No (batch) |
| Xiilab PRC (#1) | Multi-VLM + DoRA | A100-80G | — | **99.30** | No (batch) |
| **ORTHO-CAS (Ours, target)** | **SigLIP2-SO400M + 2B** | **≤24 GB (Colab L4)** | **—** | **94–97** | **Dual (Yes + Batch)** |

1. **Decoupling–Scalability Disconnect:** Appearance–action decoupling (LightAIR's orthogonal projection, GradCO's gradient-conflict mitigation) has only been explored on ~230M cross-encoders that fail to scale to 36.7k galleries, never paired with prior-preserving adaptation of compact dual-encoders like SigLIP2 (which already reaches 90.89% mAP / 98.60% R@10 zero-shot at <4 GB VRAM).
2. **Uniform Reranking Waste:** Top systems run expensive 8B–9B cross-encoders across all queries (~98,900 passes in UIT), even though most queries are unambiguous in Stage 1.
3. **Closed-World Evaluation Bias & Sim2Real Pitfalls:** Leaderboard leaders gain ~2 mAP from global bipartite matching across all test queries (impossible in live CCTV streaming). Meanwhile, SMART Lab (`2610.31930`) showed naive synthetic augmentations backfire on Sim2Real (query paraphrasing −7.21% mAP, naive ID hard-negative mining −3.36%, watermarks −0.26%).

---

## 2. Empirical Pilot Audit (Zero-Training Evidence Driving Design)

Before writing training code, we executed six targeted zero-training audits on PAB2026 metadata (10 shards = 135,490 rows; projected 1,016,175 rows across 75 shards), a 3k synthetic proxy gallery (`imgs_0`), and the **full 36,773-image real test gallery** (encoded in 35.2 min on a free Colab Tesla T4, yielding an **84.72 MB FP16 index** with `<1.0 ms/query` matmul search):

| Audit | Key Measured Finding | Architectural Decision in ORTHO-CAS |
| :--- | :--- | :--- |
| **Exp 1 / 1B** (Metadata & Tokenizer) | 18,295 unique prompt slots (~55.5× diffusion re-generations across 75 shards); `falling` = **24.72%** of all rows (**39.34%** of anomalies); **no explicit `hard_i`/`hard_c` columns** (`goal`↔`full` shared-ID pairs match scenes only **3.69%**); **31.95%** (`632/1,978`) real test queries exceed SigLIP2's 64-token limit (max 127). | Replace naive uniform sampling with **Action×Scene Stratified Core-Set**; replace index pairing with **visual embedding-mined counterfactuals**; add **long-query fusion** to Stage 1. |
| **Exp 2A** (Zero-Shot SigLIP2 Proxy, 3k/1k) | Overall `R@1=77.6%`, `R@12=98.5%`, `mAP=85.14%`. Truncated `>64 tok` queries drop **−12.49 pp R@1** (`81.70%` → `69.21%`). Among 224 misses, **93.3%** are recoverable in Top-12, **82.59%** have wrong action, **62.05%** have high visual similarity ($\ge 0.70$) with different action. Bottom 35% margin captures **81.7%** of all R@1 errors (`p0–p20` R@1=`34.5%` vs `p80–p100` R@1=`99.5%`). **86.23%** (`2,587/3,000`) of images have a different-action visual NN with cosine sim $\ge 0.75$ (mean `0.8199`). | Confirms Stage 1 achieves near-ceiling recall (`R@12=98.5%`) while errors stem from appearance-over-action confusion and truncation; validates **embedding-mined counterfactuals** and **Top-12 selective routing**. |
| **Exp 2C** (Long-Query Fusion & Core-Set) | Naive 50/50 two-chunk `[0:64]+[64:128]` **regresses** `>64 tok` R@1 by **−5.19 pp** (`69.21%` → `64.02%`) due to tail-stub dilution. **`sentence_window_score_mean_max`** boosts `>64 tok` by **+4.27 pp R@1** (`73.48%`, `R@12=99.09%`, `mAP=82.51%`); single-vector **`sliding_head_tail_75_25`** adds **+3.96 pp** (`73.17%`) at zero extra search cost. A **200k** core-set (`80.32%` reduction) retains **100.0%** of `8,270` actions and `24,288` strata, cutting `falling` to `2.37%`. | Adopt **Sentence-Window Mean-Max** (and single-vector Sliding Head-Tail) in Stage 1; lock **150k–200k Action×Scene core-set** budget. |
| **Exp 2B** (Full Real PAB2026 Test Audit) | Real test margins (`p50=0.00653`, `p35=0.00409`) are **4.6× tighter** than synthetic 3k (`p50=0.03003`). Severe hubness: only `1,640` unique Top-1s for `1,978` queries — **30.18%** (`597`) direct Top-1 collisions and **48.08%** (`951`) Top-1s appearing in another query's Top-2. Confirms `two_chunk` shrinks real margins (`p50→0.00601`) while `sliding_head_tail` widens them (`p50→0.00677`). | **Rule out fixed synthetic margin thresholds** → use **Batch-Quantile Routing**; add **Stage-1 Hubness Suppression** (Dual-Softmax / QB-Norm) + collision routing. |
| **Exp 3** (Stage-2 2B Reranker vs Visual Duel, 60 hard queries) | `Qwen3-VL-Reranker-2B` (BF16, `0 NaN`, `739.9 ms/pass` on M4) lifts routed `R@1: 30.0% → 100.0%` (`42 fixes, 0 regressions`) and erases the truncation gap (`34.48% → 100.0%`). Side-by-side `Qwen3-VL-2B-Instruct` Visual Duel (`1,017 ms/pass`) regresses Reranker Top-2 from `100.0%` to `93.33%` (2-pass debiased). | **Rule in** `Qwen3-VL-Reranker-2B` as primary Stage 2; **drop unconditional Pass 2B Visual Duel** (keep strictly as optional low-margin tie-break ablation). |

---

## 3. Proposed Method: ORTHO-CAS

ORTHO-CAS integrates three mutually reinforcing pillars designed for ≤24 GB GPUs.

### Pillar 1 — `WiSE-Ortho-DoRA`: Prior-Preserving Orthogonal Subspace Adaptation
- **Backbone & Long-Query Representation:** We start from `google/siglip2-so400m-patch14-384` (optional frozen visual anchor `facebook/PE-Core-L14-336` in ablation). To eliminate the 64-token truncation trap without retraining positional embeddings, Stage 1 encodes long queries via **`sentence_window_score_mean_max`** ($0.7\,\text{mean} + 0.3\,\max$ over $\le 64$-token sentence windows; or single-vector `sliding_head_tail_75_25` for zero-overhead search).
- **Action×Scene Stratified Core-Set & Embedding-Mined Counterfactuals:** From 75 shards (~1.02M images), we curate a **150k–200k** core-set (~15–20 GB on Colab NVMe) stratified by `(action, scene)` with a `falling` cap (`24.72% → 2.37%`) and 100% retention of rare action strata. Because PAB2026 lacks explicit counterfactual ID pairs, we mine **visual counterfactuals** directly in frozen SigLIP2 space: for each anchor $(I, T)$, select a high-similarity ($\cos \ge 0.75$) gallery image $I^-$ with a *different* action label (validated on 86.23% of images in Exp 2A).
- **Orthogonal Subspace Decoupling:** We freeze the base encoders and attach Weight-Decomposed Low-Rank Adaptation (**DoRA**, $r=16$, ~1.5% trainable parameters) to the upper transformer blocks, feeding two lightweight projection heads producing appearance residual $z_{\text{app}}$ and raw action residual $z_{\text{act}}$. To prevent appearance features from overpowering action semantics, we enforce exact **Gram-Schmidt orthogonalization** in the forward pass:
  $$\tilde{z}_{\text{act}} = \operatorname{norm}\!\left(z_{\text{act}} - \frac{\langle z_{\text{act}}, z_{\text{app}} \rangle}{\|z_{\text{app}}\|_2^2 + \epsilon}\, z_{\text{app}}\right)$$
  The final retrieval vector concatenates the frozen prior $v_0$ with WiSE-FT residual gate $\beta \in (0,1)$ and query-conditioned action weight $\alpha(T)$: $e = [\sqrt{1-\beta}\,v_0,\;\sqrt{\beta(1-\alpha)}\,z_{\text{app}},\;\sqrt{\beta\alpha}\,\tilde{z}_{\text{act}}]$, preserving single-matmul FP16 search (`<1 ms/query`).
- **Asymmetric Counterfactual & Anti-Overfitting Objective:**
  $$\mathcal{L} = \mathcal{L}_{\text{app}}(\text{in-batch diff-ID negatives}) + \lambda_1 \mathcal{L}_{\text{act}}(\text{margin on mined counterfactuals in }\tilde{z}_{\text{act}}) + \lambda_2 \mathcal{L}_{\text{KL}}(p_\theta \,\|\, p_{\text{frozen}})$$
  Masking visual counterfactuals from $\mathcal{L}_{\text{app}}$ removes appearance–action gradient conflict, while $\mathcal{L}_{\text{KL}}$ (plus mild CCTV blur/compression augmentation, explicitly avoiding harmful paraphrase/watermark traps) preserves real-world visual priors against synthetic diffusion artifacts.
- **Stage-1 Hubness Suppression:** To mitigate the 30.18% real-test Top-1 collision rate observed in Exp 2B, we apply **Querybank Normalization (QB-Norm)** / **Dual-Softmax** similarity re-weighting prior to routing, usable in both streaming (using a fixed reference querybank) and batch modes.

### Pillar 2 — Batch-Quantile Uncertainty-Routed Micro-VLM Verification
- **Domain-Adaptive Multi-Signal Routing:** Because real-world margins collapse 4.6× relative to synthetic validation (`Exp 2B`), ORTHO-CAS routes a query $q$ to Stage 2 only when at least one trigger fires:
  1. **Batch-Quantile Low Margin:** Top1–Top2 similarity gap $m_q$ falls in the bottom $\tau = 30\text{–}35\%$ quantile (capturing ~74–82% of all Stage-1 misses in Exp 2A).
  2. **Subspace Disagreement (Novel):** Appearance head $z_{\text{app}}$ and orthogonal action head $\tilde{z}_{\text{act}}$ disagree on Top-5 candidates.
  3. **Collision / Truncation Guard:** Top-1 gallery image collides with another query, or query length $>64$ tokens with below-median margin.
- **Selective `Qwen3-VL-Reranker-2B` Cross-Encoding:** Routed queries (~30–35%, ~600–700 of 1,978 queries) are reranked over Stage-1 Top-$K=12$ candidates using `Qwen/Qwen3-VL-Reranker-2B` (~5 GB VRAM in BF16 on Colab L4; ~3 GB INT4 on T4). This requires only **~7.2k–8.4k 2B passes** versus UIT's ~98.9k 8B passes (**~45–50× lower rerank FLOPs**, <10 min on one L4), while reading full un-truncated captions up to 127+ tokens (`Exp 3`: 42/42 fixes, 0 regressions). Guided by Exp 3, unconditional Pass 2B pairwise visual dueling is removed and kept solely as a low-margin tie-break ablation.

### Pillar 3 — `CH-SIA`: Calibrated Soft-Injective Assignment & Dual-Protocol Evaluation
- **Distractor-Matched Synthetic Validation:** To tune fusion weights, routing quantiles, and calibration parameters with zero test leakage, we construct a synthetic validation split matching the real gallery-to-query distractor ratio (**18.6:1**, mirroring 36,773:1,978).
- **Per-Source Calibration:** Because unrouted queries carry Stage-1 cosine scores while routed queries carry Stage-2 VLM logits, we fit **Platt scaling** (logistic temperature/bias) per score source on the validation split so all query–image affinities share a calibrated probability scale $p_{q,j}$.
- **Entropy-Weighted Min-Cost Flow (`CH-SIA`):** In batch-protocol evaluation, we resolve the 30.18% Top-1 collisions via minimum-cost bipartite flow with a query-specific slack penalty $\Delta_q = \Delta_0(1 - \hat{H}(p_q))$, where $\hat{H}(p_q) \in [0,1]$ is normalized Shannon entropy over Top-$K$ probabilities. Confident queries (low entropy) pay a steep penalty to yield their Top-1, whereas ambiguous queries (high entropy) flex smoothly to alternate candidates (CPU solve time <5 s).
- **Dual-Protocol & Pareto Reporting:** Every system variant is reported under **both** (a) *Streaming-Safe* (per-query independent ranking + QB-Norm) and (b) *Batch-Injective* (`CH-SIA`) protocols alongside a full **mAP vs. VRAM / GPU-hours / latency / index-MB Pareto table**.

---

## 4. Experimental Plan, Hardware Allocation & Milestones

### Hardware Allocation (Zero-Swap, ≤24 GB Tier)
- **Mac mini M4 (16 GB RAM, local):** Metadata curation, Action×Scene core-set builder, FP16 gallery search (`84.7 MB`), Platt calibration, `CH-SIA` CPU solver, error taxonomy & qualitative visualization (batch size $\le 16$, verified 2.75 GB peak RAM / 0 swaps in Exp 2C).
- **Google Colab Free T4 (15 GB) / Pro L4 (24 GB, native BF16):** Primary GPU tier for `WiSE-Ortho-DoRA` BF16 training (~14–16 GB VRAM, effective batch size 128 via gradient accumulation), full 36.7k gallery re-encoding (~15–35 min), and routed `Qwen3-VL-Reranker-2B` inference (<10 min on L4).
- **Kaggle Dual-T4 (optional backup):** Only after account phone/internet verification; used for parallel SigLIP2 DoRA ablations if unlocked.

### Ablation Ladder & Evaluation Metrics
We evaluate **mAP, R@1, R@5, R@10, R@12, peak VRAM (GB), GPU-hours, ms/query, and index size (MB)** incrementally:
1. `B0`: Frozen `SigLIP2-SO400M-384` (64-tok baseline) — *pilot audit complete*
2. `B1`: `B0` + Training-free Long-Query Fusion (`sentence_window_mean_max`) + QB-Norm Hubness Suppression
3. `M1`: `B1` + Vanilla DoRA on Action×Scene 200k Core-Set
4. `M2`: `M1` + **`WiSE-Ortho-DoRA`** (Gram-Schmidt decoupling + embedding-mined counterfactual loss + $\mathcal{L}_{\text{KL}}$)
5. `M3`: `M2` + **Batch-Quantile Routed `Qwen3-VL-Reranker-2B`** (Streaming-Safe ORTHO-CAS)
6. `M4`: `M3` + **`CH-SIA`** Platt-calibrated entropy-weighted assignment (Full Batch ORTHO-CAS) + optional Pass-2B tie-break & multi-weather/OOD robustness ablations.

### Timeline & Deliverables
- **Dec 10, 2026 (Proposal):** Submit 2-page ORTHO-CAS proposal backed by zero-training pilot audits (`Exp 1–3`); fix `README.md` citation (`2411.17776`).
- **Dec 19, 2026 (Progress Report):** Build 18.6:1 synthetic validation split & 200k Action×Scene core-set; complete `B0`, `B1`, `M1`, and initial `M2` training + quantitative validation results.
- **Jan 5, 2027 (Final Presentation) & Jan 9, 2027 (Final Report):** Full ablation ladder (`B0→M4`), streaming vs. batch protocol comparison, error taxonomy breakdown, and mAP-vs-VRAM Pareto analysis.

---

## Key References
1. Yang et al., *Beyond Walking: A Large-Scale Image-Text Benchmark for Text-based Person Anomaly Search (PAB / CMP)*, ICCV 2025 (`arXiv:2411.17776`).
2. LightAIR: *Orthogonal Null-Space Projection for Appearance–Action Decoupling in TPAS*, 2026 (`arXiv:2608.09152`).
3. GradCO: *Behavior-Aware MoE and Conflict Offload Learning for TPAS*, 2026 (`arXiv:2610.37267`).
4. ActPair: *Action-Aligned SigLIP2 and Pairwise Pivot-Promote Reranking*, ECCVW 2026 (`arXiv:2608.23503`).
5. FaLCon (`arXiv:2608.09474`), SMART Lab (`arXiv:2610.31930`), SSDC (`arXiv:2604.23282`), SCA (`arXiv:2502.03230`), SCOUT (`arXiv:2609.19483`), and UIT Track 4 (`github.com/aiclub-uit/aicity2026-track4`).
