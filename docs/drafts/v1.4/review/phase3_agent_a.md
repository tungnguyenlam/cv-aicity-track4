# Phase 3 — Agent A Review: Research Narrative, Novelty, Reasoning Logic & Fact-Check

**Paper:** `docs/drafts/v1.4/ortho_cas.tex` (ICML 2026 preprint template, course project report v1.4, Dec 29, 2026)  
**Scope:** Agent A (`G.1–G.5`, `S.1`, `S.4–S.7`, `S.10`, `L.5`, `AP.1`, `AP.4`, `LLM.2` + ICML/NeurIPS reviewer lens) + exhaustive fact-check of all numbers, equations, and factual claims against repository logs, code, and primary arXiv `.txt` sources.  
**Read-only compliance:** No paper, code, or git state was modified.

## Summary Counts

| Severity | Count |
|---|---:|
| FAIL | 5 |
| WARN | 14 |
| PASS | 7 |
| INFO | 4 |
| **Total** | **30** |

## Executive Assessment

1. **Does the central claim ("train the weak stage, keep the strong one") follow from the evidence?**  
   **Partially, and currently overstated.** The paper shows a stark asymmetry on Test (+35.7 mAP for adapting frozen SigLIP2 vs. −0.93 to −1.41 mAP for replacing released Qwen3-VL-Reranker-2B with one LoRA run). However, it does **not** isolate whether the reranker loss comes from *synthetic data in general* or from *one over-trained, resolution-mismatched recipe* (384 px train vs. 768 px test, logit gap blowing up from 2 to 37, full replacement instead of ensembling, no early stopping on real data, and a 29,952-pair mixed cache on Test K50). Worse, the rule is operationally circular on the team's own validation set: on Real val, synthetic training *helped* both the encoder (+31.76) and the reranker (+1.45 / +2.62), so following the rule without Test labels would have led to training the reranker and losing ~1 mAP on Test.
2. **What will a skeptical ICML reviewer attack first?**  
   (a) The unresolved **48.5 mAP gap** vs. SMART Lab's frozen SigLIP2 (90.89 vs. 42.37) without ever running SMART Lab's 4-view encoding; (b) **single-recipe, mismatched-resolution** reranker fine-tuning generalizing into a two-stage rule; (c) **Real val meaning 4+ different subsets** across tables without distinct names; (d) **2.4% vs. 4.0% `falling` mismatch** (quoting the 10-shard pilot instead of the actual 75-shard training set); (e) **incomplete Test-inspection disclosure** under Track 4 FAQ 1 (inspecting Test query lengths and image sizes to design pipeline components).
3. **Readability to an outsider:** Very strong. Zero internal team labels (`B0`, `M1`–`M6`, `ucc`, `val_syn_18x`, `m3ft_r16`, `768u`) leak into the prose. The writing is crisp, direct, and unusually honest about negative results and post-hoc submissions.
4. **Honesty of limitations & rule compliance:** Much better than average (discloses 16 Test submissions, FAQ 1 tension, post-hoc design choices, dirty 8B-zoom ablation, single seed, and submitting `statement check` despite failing validation). Needs three additions: Test distribution inspection (`32% > 64 tok`, `median 296 px`), the `m3ft_r16` K50 mixed teammate cache, and explicit clarification of `PAB2025 train` annotation reuse.

---

## Detailed Findings

### FAIL Findings

#### A-01 — `FAIL` | `P0` | Factual error: wrong post-curation `falling` share (pilot vs. actual training set)
- **Location:** Section 2 (`sec:data`), line 74
- **Search:** `caps frequent ones: ``falling'' drops from 24.7\% to 2.4\% of the rows.`
- **Evidence:**  
  - `WORKLOG.md:55` (10-shard pilot curve, Dec 7): ``cutting `Falling` from `24.72%` to `2.37%` ``  
  - `data/curated/curation_report.json` (actual 75-shard 200k training core-set): `"budget": 200000, "selected_count": 200000, "falling_cap": 20000, "falling_cap_ratio": 0.1, "falling_count": 8000, "falling_share": 0.04`  
  - `WORKLOG.md:116`: `` `200,000` train core-set (`100%` retention of `13,899` actions, `2,190` scenes, `46,295` Action×Scene strata; `falling=4.0%`) ``
- **Issue:** The paper reports the 10-shard pilot projection (`2.4%`) instead of the actual 75-shard training subset (`4.0%`, 8,000 of 200,000 rows).
- **Replacement:**  
  `caps frequent ones: ``falling'' drops from 24.7\% in the 10-shard audit to 4.0\% (8,000 rows) of the final 200,000-pair training subset.`

#### A-02 — `FAIL` | `P0` | Overclaiming & confounded central hypothesis (`G.4`, `G.5`)
- **Location:** Abstract (line 50), Introduction (lines 59, 64), Section 4.2 (line 246)
- **Search:** `We find that the better choice depends on how well the model already works.`  
  `A controlled comparison of synthetic training at two stages of the same system. It adds more than 30 mAP to the frozen dual encoder and removes 0.9 to 1.4 mAP from the reranker`
- **Evidence:**  
  - `WORKLOG.md:337,348`: `m3ft_r16` was trained *once* on 60k anchors at **384 px** (LM-only LoRA, 3,750 steps), causing logits to explode from `GT +1.6 / others -0.5` (gap ~2.1) to `GT +9.5 / others -27.5` (gap ~37.0). It replaced the base reranker outright (rather than ensembling) and was tested at **768 px** (`WORKLOG.md:366`).
  - `WORKLOG.md:370`: Winner Xiilab (`99.30`) *did* successfully fine-tune `Qwen3-VL-Reranker-2B` (~1,024 vision tokens, bidirectional loss, 7,000 examples, step picked on ucc pairs, ensemble weight `0.2`).
  - `WORKLOG.md:375`: `M4_SFT_K50` used a cache containing 29,952 teammate pairs mixed with local runs.
  - `WORKLOG.md:339` / `tab:synthetic`: On Real val, fine-tuning the 2B reranker *gained* `+1.45` (K20) and `+2.62` (K50). Thus a practitioner using Real val alone could not tell which stage should remain unmodified.
  - The reranker is evaluated on the *already fine-tuned* encoder's shortlist, not the frozen encoder's shortlist, and `Qwen3-VL-Embedding-8B` is never evaluated standalone on Test.
- **Issue:** Framing one over-trained, resolution-mismatched 2B reranker LoRA replacement as a "controlled comparison" establishing a general rule ("train the weak stage, keep the strong one") overclaims. `sec:synthetic` line 248 hedges appropriately, but the Abstract, Intro, and section titles do not.
- **Replacement:**  
  - Abstract: `On our tested recipes for the AI City Challenge 2026 Track~4 test set, synthetic training lifts a frozen SigLIP2 dual encoder by more than 30 points to 78.08 mAP, whereas replacing a released Qwen3-VL-Reranker-2B with a 384~px LoRA-adapted version lowers it by 0.9 to 1.4 points (despite gaining on Real val).`  
  - Intro contribution 1: `A two-stage test of the same synthetic core-set: adapting the weak frozen dual encoder adds 35.7 mAP on Test, while replacing the strong released 2B reranker with one synthetic LoRA run removes 0.9 to 1.4 mAP (\cref{sec:synthetic}).`

#### A-03 — `FAIL` | `P0` | Unresolved 48.5 mAP discrepancy with SMART Lab's frozen SigLIP2 (`G.4`, `G.5`)
- **Location:** Section 4.2 (`sec:synthetic`), line 250
- **Search:** `How weak the frozen encoder is depends on the setup. \citet{denteh2026smartlab} report 90.89 mAP on Test for a frozen SigLIP2 that encodes four views of each image. We could not reproduce this. Our frozen encoder reaches 76.9 mAP on the 1,978 images of the previous edition, so the pipeline works, and falls to 42.4 when the gallery grows to 36,773 images and the queries are reworded.`
- **Evidence:**  
  - `arxiv/2610.31930.txt:232` (SMART Lab): `"The frozen SigLIP2 branch encodes four image views: the full image, its horizontal flip, and upper and lower 60% crops. These embeddings are averaged and renormalized into a single gallery representation. The complete query is processed by the SigLIP2 text encoder without paraphrasing"`  
  - `arxiv/2610.31930.txt` Table 3: `SigLIP2, frozen standalone: 90.8875 mAP, 84.0860 R@1, 98.5990 R@10` (same table reports `Qwen3-VL ensemble, validation-weighted: 92.5510 / 87.3610 / 98.9889`, matching Table 1 Test results).  
  - `WORKLOG.md:163`: `mAP 76.89 / R@1 65.42` on PAB2025 test (1,978 images, single view). No 4-view frozen SigLIP2 experiment exists in the repo or logs.
- **Issue:** A **48.5 mAP gap** (`90.89` vs. `42.37`) on the exact same Test set using the exact same model family is a red flag that reviewers will immediately suspect is a bug (checkpoint mismatch, preprocessing, text truncation/pooling, or missing 4-view). Saying "We could not reproduce this" without running 4-view encoding is inaccurate and unconvincing. (Note: SMART Lab also uses "full query without paraphrasing", and likely a different model variant/implementation or different text-length handling.)
- **Replacement:**  
  `How weak the frozen encoder is depends strongly on the setup. \citet{denteh2026smartlab} report 90.89 mAP on Test for a frozen SigLIP2 using four image views (full image, horizontal flip, and upper/lower 60\% crops) and full-query encoding. We did not run their four-view setup; our single-view, 64-token, raw-text frozen SigLIP2 SO400M baseline reaches 76.9 mAP on the 1,978 images of the previous edition and falls to 42.4 mAP on Test (36,773 images, reworded queries). Whether four-view encoding, input resolution, or an unspecified checkpoint/preprocessing difference accounts for the 48.5-point gap remains open.`

#### A-04 — `FAIL` | `P1` | Ambiguous "Real val" splits & misleading "764 further videos" wording (`G.1`, `AP.4`)
- **Location:** Section 2 (`sec:data`, line 82) and throughout (`tab:synthetic`, `sec:stage1`, `tab:parts`, `tab:matching`, `app:negative`, `app:settings`)
- **Search:** `For all later reranking decisions we choose settings on one half of the queries, report the other half with a paired bootstrap 95\% confidence interval, and keep 764 further videos as a \textbf{holdout}.`
- **Evidence:**  
  - `app:settings` line 361: `"Reranker decisions use the first 1,500 queries of Real val, which come from 300 videos, against all 5,320 images... The holdout has one query from each of the other 764 videos."` (`300 + 764 = 1,064`, NOT `1,064 + 764`.)  
  - Across the paper, `"Real val"` denotes **five different query subsets**:
    1. All `5,320` queries (5 frames × 1,064 videos): `sec:stage1` (`96.0% / 96.6% / 98.7%`), `tab:synthetic` encoder rows (`26.07 -> 57.83`).
    2. First `1,500` queries (300 videos × 5 frames) vs. 5,320 gallery, half B = `750` queries: `tab:synthetic` reranker rows (`76.56 -> 78.01`, `78.28 -> 80.90`), `tab:parts` (`70.64 -> 88.97`), `tab:matching` (`All`).
    3. `one-frame Real val` (`1,500` queries / `300` videos, 1 frame/video × 5 averaged, half B = `750` queries? Check `claim_verify.md` line 1: `ucc-1f, 1500 queries`): `tab:ladder`, `fig:transfer` last 3 rows.
    4. `1,064` one-frame Real val + `1,000` COCO val2017 person queries vs. `36,000` gallery: `app:negative` (`tab:negative` bottom 4 rows).
    5. `2,640`-query short-list (only ~2.3 candidates/query, `87%` GT kept): `tab:matching` (`One` column), per `results/literature_review_check_2026-12-27.md:19-20`.
- **Issue:** An outside reader will think `holdout` adds 764 videos *beyond* Real val (total 1,828) and will assume every table row labeled "Real val" uses the same query/gallery set.
- **Replacement:**  
  `Real val contains 1,064 videos (5,320 frames). Encoder evaluations use all 5,320 queries. Later reranking decisions use the first 300 videos (1,500 queries) against all 5,320 images—selecting settings on half~A and reporting half~B with a paired bootstrap 95\% confidence interval—and reserve the remaining 764 videos (one frame per video) as a \textbf{holdout}.`  
  Also add explicit `(n=...)` labels to `tab:synthetic`, `tab:parts`, `tab:matching`, and `tab:negative` captions.

#### A-05 — `FAIL` | `P1` | Confounded offline-vs-Test comparisons in `fig:transfer` (`G.4`, `G.5`)
- **Location:** Section 4.4 (`sec:transfer`), Figure 2 (`fig:transfer`) caption (lines 257–262) & `figures/make_figures.py` (lines 38–46)
- **Search:** `Change in mAP predicted on Real val (circles, 95\% intervals) and measured on Test (diamonds) for six refinements with a predicted effect below three points. Four of the six change sign.`
- **Evidence:**  
  - `make_figures.py:41` (`fine-tuned 2B reranker, top 50`): Real val `+2.62 [+1.19, +4.04]` is **without matching** (`M3`, `w_s1` picked on half A, `78.28 -> 80.90`, `WORKLOG.md:339`), whereas Test `-0.93` is **with matching** (`M4`, `w=0.7`, `93.01 -> 92.08`, cache mixing 29,952 teammate pairs, `WORKLOG.md:375,382`).  
  - `make_figures.py:44` (`enlarged view, 8B and 2B`): Test `+0.37` mixes the enlarged view with **different M5 base weights** (`w=0.7, 2B=0.2, price t=0.15/margin=1.5` vs. `w=0.9, 2B=0.5`, `WORKLOG_origin_main.md:526,535`).  
  - Note also: row 1 (`fine-tuned 2B reranker, top 20`) *does* compare matching-off vs. matching-off (`+0.95 [-0.48, +2.41]` vs. `-1.41`), which the caption notes correctly.
- **Issue:** Plotting Real val delta and Test delta side-by-side on the same row implies an apples-to-apples transfer test when rows 2 and 5 change additional pipeline components between offline and Test.
- **Replacement:**  
  Update `fig:transfer` caption to explicitly flag both confounds:  
  `Change in mAP predicted on Real val (circles, 95\% intervals) and measured on Test (diamonds) for six refinements with a predicted effect below three points. Four of the six change sign. The last three rows use one-frame Real val. Row~1 uses the Test fusion weight without matching (+0.95 rather than +1.45 in \cref{tab:synthetic}). Row~2 compares Real val without matching against Test with matching (and a partially mixed cache; see Limitations). Row~5 mixes the enlarged view with rebuilt fusion weights (see \cref{app:settings}).`

---

### WARN Findings

#### A-06 — `WARN` | `P0` | Incomplete rule-compliance & integrity disclosures in Limitations (`S.7`)
- **Location:** Section 5 (`sec:limitations`), lines 318–322
- **Search:** `We submitted 16 different systems, listed in \cref{app:submissions}. No weight was set from a Test score, but two design decisions followed one: we dropped the fine-tuned reranker, and we carried the enlarged view over to the 8B system after it had helped the 2B system on Test.`
- **Evidence:**  
  - `arxiv/faq.txt:118` (Track 4 FAQ 1): `"The test data and its distribution must not be used in any form during the training process. Using the official test set as a validation set—even without using ground-truth labels—is not permitted. ... Any use of test set outputs (with or without labels) for model selection, threshold tuning, ensemble selection, pseudo-labeling, or post-processing adjustment is prohibited."`  
  - `ortho_cas.tex:115,124`: Test query token lengths (`32% > 64 tokens`) and Test gallery image sizes (`median longer side is 296 px`) were inspected and used to motivate sentence windows and 768 px upscaling.  
  - `WORKLOG.md:375`: `M4_SFT_K50` cache still contained 29,952 teammate pairs mixed with local runs.  
  - `WORKLOG_origin_main.md:528,537,557`: Both `M5_zoom` (CI touched 0 on half B) and `statement check` (negative on both half B and holdout) were submitted at team request despite the pre-set half-B > 0 gate; `M5_zoom` was accidentally submitted twice (same bytes, wasting quota).  
  - `WORKLOG.md:174`: `PAB2025 train` annotations (`hard_i_id`) supply a quarter of the counterfactuals (permitted by FAQ General #10, worth noting cleanly).
- **Issue:** Reviewers checking Track 4 compliance will notice the Test distribution inspection (`32% > 64 tok`, `median 296 px`) and the mixed K50 SFT cache are omitted from Limitations.
- **Replacement:** Add to `sec:limitations`:  
  `We also inspected Test input statistics—query token lengths (32\% over 64 tokens) and gallery image sizes (median longer side 296~px)—to motivate sentence-window encoding and the 768~px enlarged view. Under a strict reading of the FAQ, any use of test-set distribution statistics is prohibited. Finally, the top-50 trained-reranker submission used a score cache combining two runs (29,952 pairs from an earlier machine), and the \method submission was uploaded twice by mistake (byte-identical files, listed once in \cref{tab:submissions}). The quarter of counterfactual pairs taken from the previous edition's training annotations is allowed under the general challenge rules.`

#### A-07 — `WARN` | `P1` | Fusion-weight mismatch for `98.7%` combined top-50 recall (`G.5`)
- **Location:** Section 3.1 (`sec:stage1`), line 117
- **Search:** `The shortlist holds the 50 images with the highest $0.6\,z(s_{\text{SigLIP2}})+0.4\,z(s_{\text{Qwen}})$. The two models miss different images: on Real val the correct image is among the top 50 for 96.0\% and 96.6\% of queries alone, and for 98.7\% when they are combined.`
- **Evidence:** `WORKLOG.md:460`: `"the correct image is in the top 50 for 95.98% of queries with M2, 96.60% with Qwen, 98.70% with both (5,320 queries, equal weights)."`
- **Issue:** The prose implies `98.7%` is achieved by the `0.6/0.4` shortlist, whereas the logged run used **equal (0.5/0.5) weights** on all 5,320 Real val queries.
- **Replacement:**  
  `on all 5,320 Real val queries, the correct image is among the top 50 for 96.0\% and 96.6\% of queries alone, and for 98.7\% when combined with equal weights.`

#### A-08 — `WARN` | `P1` | Claims not verifiable from the provided evidence files (`C.2`, `G.5`)
- **Location:** Section 4.7 (`sec:cost`, line 311), Section 6 (`sec:related`, line 327), Appendix C (`tab:submissions`, lines 407–414)
- **Search:**  
  1. `On an L4 the 8B reranker peaks at 17.9~GB, so it fits a 24~GB card, but we did not run the full system on one.` (line 311)  
  2. `and the winner adapts its retriever with DoRA on a frozen backbone.` (line 327)  
  3. `tab:submissions` rows: `Trained 2B, top 20` (`R@5 96.11, R@10 97.02`), `Trained 2B, top 20, matching` (`R@5 96.41, R@10 96.92`), `8B system, second look` (`R@1 93.23, R@5 99.39, R@10 99.49`), `2B, enlarged, ranks 51--100` (`R@1 91.20, R@5 98.08, R@10 98.74`).
- **Evidence:** None of `17.9 GB`, Xiilab's `DoRA on a frozen backbone`, or those exact four rows' `R@1/R@5/R@10` values appear in `WORKLOG.md`, `WORKLOG_origin_main.md`, `method_origin_main.md`, `results/*.md`, or `arxiv/*.txt`. (They may have come from the live server UI, RunPod logs, or Xiilab's GitHub README.)
- **Issue:** Cannot be verified from the repo/scratchpad evidence pack; should be archived/cited locally (e.g., server screenshot/JSON dump and Xiilab repo path) before final submission.
- **Replacement:** Verify each against the live leaderboard JSON / RunPod log / Xiilab README and record the exact figures in `WORKLOG.md` or `results/` (or soften `17.9 GB` / `DoRA on a frozen backbone` if not confirmed).

#### A-09 — `WARN` | `P1` | Core method & reproducibility gaps (`S.5`)
- **Location:** Section 3.1 (`sec:stage1`, lines 102–114), Section 3.2 (`sec:stage2`, lines 122–128), Section 3.3 (`sec:stage3`, lines 134–144), Appendix A (`app:settings`, lines 353–362)
- **Search:**  
  - `The training loss is $\mathcal{L}=\mathcal{L}_{\text{app}}+\lambda_1\mathcal{L}_{\text{act}}+\lambda_2\mathcal{L}_{\text{KL}}$.` (line 113)  
  - `The prices are the dual variables of an entropic matching problem \citep{cuturi2013sinkhorn} in which every image can be used at most once.` (line 136)  
  - `a query can leave the price step at a margin of 1.5.` (line 355)
- **Evidence:**  
  - `src/models/losses.py`: `L_act` is **one-sided** text-to-image cross-entropy + hinge `relu(margin - (pos - cf))` (not symmetric like `L_app`); `L_KL` is symmetric row/col **reverse KL** `KL(p_student || p_teacher)` (not forward KL `p_teacher || p_student`). Zero-image placeholders for anchors without counterfactuals are masked out (`losses.py:209-211`).  
  - `src/models/wise_ortho_dora.py`: `ResidualSubspaceHead` is zero-init MLP with hidden dim `512`, `AlphaGate` has hidden dim `128`, Gram-Schmidt uses **2 passes** in FP32 with collinearity fallback (`wise_ortho_dora.py:39-61`). Training applies `sqrt(beta*(1-alpha))` symmetrically to both towers (`compose_wise_embedding`), while test time (`eval_stage1.py:268`) puts `(1-alpha)` and `alpha` on the text query vector only.  
  - `src/assignment/price_rank.py`: Solves `max_P sum P_ij s_ij + temp * H(P)` s.t. `sum_j P_ij = 1` (over candidates + private `none` slot with score `row_max - none_margin`), `sum_i P_ij <= 1`, via multiplicative dual update `lam <- max(0, lam + log(load))`. This `none` slot is never introduced in `sec:stage3`, leaving `app:settings`'s `"margin of 1.5"` unexplained.  
  - `sec:stage2` omits the exact yes/no prompt, does not state that rerankers read **raw** (not lowercased) captions (`WORKLOG.md:358`), and omits bicubic upscaling.  
  - `app:settings` omits bootstrap count (`2,000` resamples, `method_origin_main.md:113`) and split seed (`0`).
- **Issue:** An ICML reader cannot re-implement the encoder loss, the price step, or the reranker input pipeline from the paper alone.
- **Replacement:** Add one compact equation for the price-step dual optimization (with the `none` slot and dual update) in `sec:stage3`, write the exact directional forms of `L_act` and `L_KL` in `sec:stage1` (or `app:settings`), state raw-caption input & bicubic resize in `sec:stage2`, and list head dims (`512`, `128`), bootstrap resamples (`2,000`), and seed (`0`) in `app:settings`.

#### A-10 — `WARN` | `P1` | Main text credits 2B pass "+1.4" without flagging sibling-frame confound (`G.5`, `AP.4`)
- **Location:** Section 4.1 (`sec:ladder`), line 185
- **Search:** `On Real val, where we can separate them, the 8B reranker accounts for most of the gain: it lifts the new shortlist from 70.6 to 83.8 mAP, the 2B pass adds 1.4 and matching 3.6.`
- **Evidence:** Appendix B (`app:parts`, line 366) and `WORKLOG.md:479`: `"On one-frame Real val, the 2B pass has no measurable effect (removing it changes mAP by +0.05 [-0.32, +0.45]), so its gain in the table comes from telling neighboring frames apart."`
- **Issue:** A reader skimming the main text gets the impression that the 2B pass is a validated +1.4 mAP contributor to \method, when on sibling-free Real val (closer to Test) it contributes nothing measurable.
- **Replacement:**  
  `On five-frame Real val (\cref{tab:parts}), the 8B reranker lifts the shortlist from 70.6 to 83.8 mAP, the 2B pass adds 1.4, and matching adds 3.6; however, on one-frame Real val the 2B pass has no measurable effect (+0.05 $[-0.32, +0.45]$), suggesting its five-frame gain comes mainly from separating neighboring frames.`

#### A-11 — `WARN` | `P1` | Imprecise descriptions in `sec:matching` (`G.5`)
- **Location:** Section 4.3 (`sec:matching`), lines 257, 259
- **Search:**  
  1. `With the 8B reranker alone, the partner frame is ranked first for 6.2\% of the queries. Matching lowers this to 2.9\% and raises mAP from 91.5 to 95.6.`  
  2. `the entropy weights in \cref{eq:cost} change mAP by 0.06 to 0.22 points.`
- **Evidence:**  
  1. `runs/twin/eval.txt:3-4`: `8B, no matching` runs on top of the **hybrid shortlist** (`first stage mAP 85.04`), not the 8B reranker in isolation.  
  2. `runs/assign/phase4_summary.md:24` and `WORKLOG.md:279`: entropy weighting `+0.06 to +0.22 mAP` was measured on the **2B system**, not the 8B system.
- **Issue:** Minor over-generalization of scope in both sentences.
- **Replacement:**  
  1. `Before matching (hybrid shortlist plus 8B reranker), the partner frame is ranked first for 6.2\% of queries. Matching lowers this to 2.9\% and raises mAP from 91.5 to 95.6.`  
  2. `on the 2B system, the entropy weights in \cref{eq:cost} add only 0.06 to 0.22 mAP over unweighted regret.`

#### A-12 — `WARN` | `P1` | Missing scope qualifier for `2 to 37` logit gap & R@5/R@10 drops (`G.5`)
- **Location:** Section 4.2 (`sec:synthetic`), line 246
- **Search:** `in a sample of 20 Synthetic val queries, the mean score gap between correct and wrong images grows from 2 to 37. On Test, R@5 and R@10 change by less than one point, so the loss is in the order of the first few images.`
- **Evidence:**  
  - `WORKLOG.md:348`: `On 20 val_syn_18x queries x K10: ... logits much wider than base (GT ~+9.5, others ~-27.5 vs +1.6 / -0.5).`  
  - `tab:submissions`: R@5 drops `-0.30` (K20), `-0.10` (K20+match), `-0.76` (K50+match); R@10 drops `-0.05`, `-0.15`, `-0.36`.
- **Issue:** Specify `top 10` for the gap calculation, and note that R@5/R@10 *decrease* slightly in all three settings (up to `-0.76` at K50), rather than neutrally "change".
- **Replacement:**  
  `in a sample of 20 Synthetic val queries (top 10 candidates each), the mean logit gap between the correct image and the other nine grows from about 2 to 37. On Test, R@5 and R@10 drop by 0.05 to 0.76 points, so most of the loss is in the order of the top few images.`

#### A-13 — `WARN` | `P1` | Uncited assumption (`L.5`) & missing token statistic
- **Location:** Section 3.1 (`sec:stage1`, line 100) and Section 3.2 (`sec:stage2`, line 124)
- **Search:**  
  1. `A single embedding trained with a contrastive loss can satisfy most of the training data through clothing and scene alone.`  
  2. `The standard preprocessing only shrinks images, so these reach the model as very few visual tokens.`
- **Evidence:**  
  1. No citation or dataset measurement supports "most of the training data" (e.g., frozen SigLIP2 on PAB2025 test scores 83.46 normal vs. 70.33 anomaly, `WORKLOG.md:163`, and `82.6%` of Exp 2A misses have wrong action, `WORKLOG.md:41`).  
  2. `method_origin_main.md:89`: `"about half of the gallery reaches the model at ~70 visual tokens even at 768 px."`
- **Issue:** Violates `L.5` (unhedged, uncited claim about model behavior) and misses a crisp supporting number in `sec:stage2`.
- **Replacement:**  
  1. `A single embedding trained with a contrastive loss can rely heavily on clothing and scene cues when they already distinguish most batch negatives \citep{yang2025beyond,yuksekgonul2023bow}.`  
  2. `The standard preprocessing only shrinks images, so about half of the Test gallery reaches the model at roughly 70 visual tokens even with a 768~px limit.`

#### A-14 — `WARN` | `P1` | Contribution 2 slightly overstates Test stage attribution (`G.2`)
- **Location:** Introduction, line 65
- **Search:** `A complete system that reaches 96.54 mAP on the official test set, with the effect of each stage measured there (\cref{sec:ladder}).`
- **Evidence:** `tab:ladder` caption (line 152) correctly admits: `"The second block replaces the shortlist and the reranker at once, so its first row is not a single-step ablation."` There is also no Test ablation isolating `Qwen3-VL-Embedding-8B`, the `2B pass`, or `prices` inside the 8B system, and no no-matching Test baseline for the 8B system.
- **Replacement:**  
  `A complete system that reaches 96.54 mAP on the official test set, with major stage transitions measured there and remaining sub-components analyzed on Real val (\cref{sec:ladder}).`

#### A-15 — `WARN` | `P1` | Missing model names & dataset details in Appendices D and E (`AP.1`, `AP.5`)
- **Location:** Appendix D (`app:negative`, lines 428–447) and Appendix E (`app:matching`, lines 458–468)
- **Search:**  
  - `Late-interaction retriever, Real val` / `Listwise reranking of the top 5 (2B)` / `Gallery captions in the shortlist (2B)` (lines 440–444)  
  - `They were tested on a broader set of 1,064 Real val queries and 1,000 person queries from COCO \citep{lin2014coco} with 36,000 gallery images.` (line 428)  
  - `Matching rules on the same scores: mAP on Real val with all frames and with one frame.` (line 461)
- **Evidence:**  
  - `WORKLOG.md:517`: COCO+Real val gallery uses COCO `train2017` people as distractors, long side `<= 320 px`, evaluated with the 8B reranker (no 2B pass). The late-interaction model is `Ops-ColQwen3-4B` (`WORKLOG.md:515`); gallery captioner is `Qwen3-VL-2B-Instruct` + `Qwen3-Embedding-0.6B` (`WORKLOG.md:401`); listwise reranker is `Qwen3-VL-2B-Instruct` (`WORKLOG.md:305`).  
  - `results/literature_review_check_2026-12-27.md:19-20`: The `One` column in `tab:matching` is a **`2,640`-query short-list** averaging only **`2.3` candidates/query (`87%` GT kept)** — very different from the `1,500`-query `one-frame Real val` defined in `app:settings`!
- **Issue:** Outsiders cannot reproduce `tab:negative` without model names and gallery construction, and `tab:matching`'s `One` column is substantially easier/narrower than the paper's `one-frame Real val`.
- **Replacement:** Name `Ops-ColQwen3-4B`, `Qwen3-VL-2B-Instruct`, and `Qwen3-Embedding-0.6B` in `app:negative`, briefly state the `COCO val2017/train2017, max side 320 px` construction (and note no 2B pass), and add to `tab:matching`'s caption: `The one-frame column uses 2,640 queries with short candidate lists (mean 2.3 candidates, 87\% GT kept).`

#### A-16 — `WARN` | `P1` | Failure table leans heavily on caption noise rather than model mistakes (`S.6`)
- **Location:** Section 4.5 (`sec:errors`), Table 4 (`tab:failures`, lines 281–304)
- **Search:** `The first is a real mistake. In the other three, the caption does not contain the information needed to find the right image.`
- **Evidence:** Confirmed verbatim in `data/twin/twin.json` (all 4 queries/captions exist). However, 3 of 4 rows illustrate dataset/caption artifacts (identical captions, black frame, ambiguous scene), and only 1 row shows a model error (color mismatch). No images are shown, and no sentence explains why images are omitted.
- **Issue:** Readers of a vision-language retrieval paper want to see what the *model* gets wrong (action confusion, person-attribute swap, pose/scene confusion), not primarily broken captions.
- **Replacement:** Replace one or two caption-noise rows with genuine model errors (e.g., wrong action or multi-person attribute swap) — keeping one noise example to document the Qwen2-VL captioning flaw — and add one sentence explaining that images are omitted because they come from UCF-Crime.

#### A-17 — `WARN` | `P2` | Missing key context in `sec:data`, `sec:transfer`, and `tab:prior`
- **Location:** Section 2 (line 82), Section 4.1 (line 214), Section 4.4 (line 255)
- **Search:**  
  1. `72\% of its images have a near-duplicate, against 1.6\% in Test.` (line 82)  
  2. `A Qwen model wrote its captions and 92\% of them begin with ``the image shows''` (line 255)  
  3. `\citet{phamduy2026protocol} use the same released 8B reranker as we do, so their lead must come from elsewhere` (line 214)
- **Evidence:**  
  1. `results/ucc_error_analysis_2026-12-26.md:39`: near-duplicate = `16x16 grayscale thumbnail cosine > 0.95`.  
  2. Verified on `data/twin/twin.json`: `91.7%` exact `"the image shows"`, `99.6%` start with `"the image "`.  
  3. `results/literature_review_check_2026-12-27.md:35,41`: `xiilab2026prc` puts weight **`0.0`** on zero-shot 8B reranker (using fine-tuned InternVL3.5-30B at `0.7` and Pixtral-12B at `0.4`), and `phamduy2026protocol` tuned its ablations on `PAB2025 test` (which overlaps Test gallery!).
- **Issue:** Adding those three concise details makes the scientific comparison noticeably sharper and fairer (note `phamduy2026protocol`'s overlap caveat is directly relevant to `sec:data`'s leakage decision!).
- **Replacement:** Define near-duplicate (`16×16` grayscale cosine `>0.95`), note `phamduy2026protocol`'s validation on the overlapping 2025 test set in `sec:ladder`/`sec:data`, and mention `xiilab2026prc`'s `0.0` weight on zero-shot 8B reranker in `sec:synthetic` or `sec:related`.

#### A-18 — `WARN` | `P2` | Unreferenced appendix labels (`AP.4`)
- **Location:** `app:settings` (line 350), `app:parts` (line 364)
- **Search:** `The appendix gives the details.` (line 82) / `On Real val, where we can separate them` (line 185)
- **Evidence:** Regex audit confirms `Missing refs: []`, but `app:settings` and `app:parts` are never explicitly referenced via `\cref`.
- **Replacement:** Replace `"The appendix gives the details."` with `"\Cref{app:settings} gives the details."` and add `"(\cref{tab:parts})"` at line 185.

#### A-19 — `WARN` | `P2` | Missing Broader Impact / Ethics paragraph (`LLM.2` / ICML 2026 template)
- **Location:** End of main body, before Bibliography (line 344)
- **Search:** `\section*{Use of Language Models}` (no Broader Impact / Ethics section)
- **Evidence:** For an ICML 2026 template report on person anomaly search in surveillance footage (using UCF-Crime & synthetic data), a brief 3–4 line Ethics/Broader Impact statement is standard. (Acceptable to omit if the course rubric does not ask for it, but worth noting.)
- **Replacement:** Add a 3-sentence `\section*{Broader Impact}` noting surveillance/privacy dual-use risks, bias/false-positive hazards in anomaly retrieval, and the benchmark's use of synthetic training pairs to reduce reliance on real footage.

---

### PASS Findings

- **A-20 — `PASS` | `P2` | Strong narrative conflict (`G.3`)**  
  - Search: `This creates a conflict. Training on the synthetic pairs teaches the task but also pulls a model towards synthetic images.` (Intro, line 57)  
  - Clear, concrete tension grounded in opposing published findings (SMART Lab vs. Xiilab).
- **A-21 — `PASS` | `P2` | Explicit contribution list (`G.2`)**  
  - Search: `Our contributions are:` (Intro, lines 62–67)  
  - Concisely states three contributions that map directly to sections (`sec:synthetic`, `sec:ladder`, `sec:transfer`).
- **A-22 — `PASS` | `P2` | Clean, reader-centered terminology (`G.1`)**  
  - Verified across all 481 lines: zero leaked internal labels (`B0`, `M1`–`M6`, `ucc`, `val_syn_18x`, `m3ft_r16`, `768u`, `claims`, `twin`). Plain descriptive names throughout.
- **A-23 — `PASS` | `P2` | Clean Introduction boundary (`S.4`)**  
  - Lines 53–67 contain no hyperparameters, tool versions, or data shard details.
- **A-24 — `PASS` | `P2` | Conclusion adds insight beyond Abstract (`S.10`)**  
  - Search: `The results also change how we would run such a project again.` (line 336)  
  - Reflects on >90 mAP validation limits, advocates small real eval sets with independent captions, and proposes minimal-edit synthetic attribute pairs as next work.
- **A-25 — `PASS` | `P2` | LLM disclosure present (`LLM.2`)**  
  - Search: `\section*{Use of Language Models}` (line 344)  
  - Explicitly states AI assistants wrote code, checked references, and edited text, with full author responsibility.
- **A-26 — `PASS` | `P2` | Cited paper numbers match primary arXiv `.txt` sources (`C.1`, `C.2`)**  
  - Verified directly against scratchpad `.txt` extracts: SMART Lab (`67.25/58.19`, `90.89`, `94.78/90.85`, `-0.23`), ActPair (`90.14/84.88`, `81.68` → `81.7` fine-tuned SigLIP2 on Challenge Set), FaLCon (`95.41/94.44`, standalone retrievers `73.19–77.52` → `73 to 78`), SCOUT (`84.25/75.63`, val wrong-sign finding), Overview (`2608.17044`: `99.30`, `98.35`, `95.41`, `94.78`, `84.25`), PAB (`2411.17776`: `1,013,605` synthetic, `989` pairs / `1,978` images, Qwen2-VL captions, OOPS! & UCF-Crime).

---

### INFO Findings

- **A-27 — `INFO` | `P2` | 0.01 difference in Frozen SigLIP2 Test mAP across logs**  
  - Search: `Frozen SigLIP2 & -- & 42.37` (`tab:ladder`, line 161)  
  - Evidence: `WORKLOG.md:153` records `42.38`, `WORKLOG.md:222` records `42.37`. Paper consistently uses `42.37` (later server read). Harmless; verify exact server decimals once.
- **A-28 — `INFO` | `P2` | Off-by-one raw training count (`1,013,605` vs. `1,013,606`)**  
  - Search: `The training split holds 1,013,605 synthetic pairs.` (line 74)  
  - Evidence: PAB paper (`2411.17776.txt:222`) states `1,013,605`, matching the paper; `data/curated/curation_report.json` counts `1,013,606` (`raw_total_rows`). Confirm whether one shard had a blank/duplicate row.
- **A-29 — `INFO` | `P2` | Two uncited bibliography entries**  
  - `bai2025qwen3vl` and `radford2021clip` appear in `ortho_cas.bib` but are never cited in `ortho_cas.tex`. Remove or cite where appropriate.
- **A-30 — `INFO` | `P2` | Verify timestamp order of Dec 26 submissions in `tab:submissions`**  
  - `8B system` (`96.17`), `second look` (`96.02`), and `2B, enlarged, ranks 51--100` (`94.29`) all carry date `2026-12-26` in the logs; exact within-day order cannot be checked from markdown logs alone.

---

## Complete Number & Claim Fact-Check Table

| # | Location | Paper Value / Claim | Evidence Source | Source Value | Status |
|---|---|---|---|---|---|
| 1 | Abstract, `sec:data`, `tab:ladder` | 1,978 queries; 36,773 gallery images; 989 videos × 2 | `WORKLOG.md:33,64,578`, `2411.17776.txt:205` | 1,978 q; 36,773 g; 989 pairs | **MATCH** |
| 2 | `sec:data` L74 | 1,013,605 synthetic training pairs | `2411.17776.txt:222` (`curation_report.json`: 1,013,606) | 1,013,605 (off-by-1 in local JSON) | **MATCH** (INFO A-28) |
| 3 | `sec:data` L74 | Subset 200,000 pairs; `falling` drops `24.7%` → **`2.4%`** | `WORKLOG.md:31,55` vs. `curation_report.json` / `WORKLOG.md:116` | Raw `24.72%`; **actual 75-shard core-set `4.0%` (8,000/200,000)** | **MISMATCH** (FAIL A-01) |
| 4 | `sec:data` L74 | Counterfactual coverage `99.2%`; quarter from prev. edition | `WORKLOG.md:181` | `99.16%` (rounds to 99.2%); given `50,093` = `25.0%` | **MATCH** |
| 5 | `sec:data` L76 | All 1,978 prev. edition test images reappear in Test | `WORKLOG.md:155` | `1,978/1,978` byte-identical | **MATCH** |
| 6 | `sec:data` L79 | Synthetic val: 1,000 queries, 18,600 images (18.6× ratio) | `curation_report.json` | 1,000 q, 18,600 g, ratio `18.6` | **MATCH** |
| 7 | `sec:data` L80 | Real val: 5,320 frames, 1,064 videos, 0 overlap with Test | `WORKLOG.md:155`, `ucc_error_analysis:18` | 5,320 imgs, 1,064 videos, 0 byte-identical | **MATCH** |
| 8 | `sec:data` L82 | `72%` near-duplicates in Real val vs `1.6%` in Test | `ucc_error_analysis_2026-12-26.md:39` | `72.0%` vs `1.6%` (16×16 gray cos > 0.95) | **MATCH** (WARN A-17) |
| 9 | `sec:data` L82 | "keep **764 further** videos as a holdout" | `app:settings` L361 (`300 + 764 = 1,064`) | 764 *remaining* of the 1,064 videos | **MISMATCH** (FAIL A-04) |
| 10 | `sec:stage1` L115 | `32%` of Test queries > 64 tokens | `WORKLOG.md:33,67` | `31.95%` (632/1,978) | **MATCH** |
| 11 | `sec:stage1` L117 | Top-50 recall Real val: `96.0%`, `96.6%`, combined `98.7%` | `WORKLOG.md:460` | `95.98%`, `96.60%`, `98.70%` (**equal weights, NOT 0.6/0.4**) | **MISMATCH** (context, WARN A-07) |
| 12 | `sec:stage2` L124 | Gallery median longer side `296 px` | `WORKLOG.md:355` | `p10/p50/p90 = 180/296/864 px` | **MATCH** |
| 13 | `sec:stage2` L126 | Split into 5–6 short statements | `WORKLOG_origin_main.md:552` | `~5.5` checkable statements | **MATCH** |
| 14 | `tab:ladder` | Frozen SigLIP2 Test: `42.37 / 30.84 / 57.79 / 66.73` | `WORKLOG.md:222` (L153: `42.38`) | `42.37 / 30.84 / 57.79 / 66.73` | **MATCH** (INFO A-27) |
| 15 | `tab:ladder` | + DoRA, lower, windows: `76.69 / 65.72 / 90.85 / 94.24` | `WORKLOG.md:221` | `76.69 / 65.72 / 90.85 / 94.24` | **MATCH** |
| 16 | `tab:ladder` | + two heads, CFs: 1f `83.52`; Test `78.08 / 67.34 / 91.35 / 94.79` | `WORKLOG.md:220,478` | 1f `83.52`; Test `78.08 / 67.34 / 91.35 / 94.79` | **MATCH** |
| 17 | `tab:ladder` | + 2B reranker top 20: `91.02 / 86.35 / 96.41 / 97.07` | `WORKLOG.md:250` | `91.02 / 86.35 / 96.41 / 97.07` | **MATCH** |
| 18 | `tab:ladder` | + matching: 1f `90.51`; Test `92.60 / 89.33 / 96.51 / 97.07` | `WORKLOG.md:278,478` | 1f `90.51`; Test `92.60 / 89.33 / 96.51 / 97.07` | **MATCH** |
| 19 | `tab:ladder` | + top 50: `93.01 / 89.48 / 97.37 / 97.98` | `WORKLOG.md:381` | `93.01 / 89.48 / 97.37 / 97.98` | **MATCH** |
| 20 | `tab:ladder` | + enlarged view (2B): `93.80 / 90.85 / 97.32 / 97.98` | `WORKLOG.md:429` | `93.8032 / 90.8493 / 97.3205 / 97.98` | **MATCH** |
| 21 | `tab:ladder` | 8B system: 1f `96.61`; Test `96.17 / 93.88 / 98.89 / 99.44` | `WORKLOG.md:472,478` | 1f `96.61`; Test `96.17 / 93.88 / 98.89 / 99.44` | **MATCH** |
| 22 | `tab:ladder` | ORTHO-CAS (8B+2B zoom): 1f `97.02`; Test `96.54 / 94.24 / 99.14 / 99.49` | `claim_verify.md:5`, `WORKLOG_origin_main.md:528` | 1f `97.02`; Test `96.54 / 94.24 / 99.14 / 99.49` | **MATCH** |
| 23 | `tab:ladder` | + statement check: 1f `96.96`; Test `96.74 / 94.59 / 99.19 / 99.49` | `claim_verify.md:6`, `WORKLOG_origin_main.md:559` | 1f `96.96`; Test `96.74 / 94.59 / 99.19 / 99.49` | **MATCH** |
| 24 | `sec:ladder` L183 | Deltas: `+34.3`, `+12.9`, `+1.6` mAP / `+3.0` R@1 | Computed from `tab:ladder` | `+34.32`, `+12.94`, `+1.58`, `+2.98` | **MATCH** |
| 25 | `sec:ladder` L185 | 8B jump `+2.4`; Real val `70.6 → 83.8`, 2B `+1.4`, match `+3.6`, price `+0.2` (CI incl. 0) | Computed + `WORKLOG.md:453-459` | `+2.37`; `70.64 → 83.78`, `+1.37`, `+3.60`, `+0.22 [-0.13,+0.56]` | **MATCH** (WARN A-10) |
| 26 | `tab:prior` | CMP (SMART Lab) `67.25 / 58.19` | `arxiv/2610.31930.txt:309-311` | `67.2485 / 58.1901` | **MATCH** |
| 27 | `tab:prior` | SCOUT `84.25 / 75.63` | `arxiv/2609.19483.txt:508-509` | `84.25 / 75.63` | **MATCH** |
| 28 | `tab:prior` | ActPair `90.14 / 84.88` | `arxiv/2608.23503.txt:476-479` | `90.14 / 84.88` | **MATCH** |
| 29 | `tab:prior` | SMART Lab `94.78 / 90.85` | `arxiv/2610.31930.txt:335-336` | `94.7815 / 90.8493` | **MATCH** |
| 30 | `tab:prior` | FaLCon `95.41 / 94.44` | `arxiv/2608.09474.txt:576-577` | `95.4078 / 94.4388` | **MATCH** |
| 31 | `tab:prior` | `phamduy2026protocol` `98.35 / 97.22` | `arxiv/2608.17044.txt`, `2610.31930.txt` | `98.3535 / 97.2194` | **MATCH** |
| 32 | `tab:prior` | `xiilab2026prc` `99.30 / 98.74` | `arxiv/2610.31930.txt:355` | `99.3020 / 98.7361` | **MATCH** |
| 33 | `sec:ladder` L214 | Gaps to #3 and #1: `1.8` and `2.8` mAP | Computed | `98.35 - 96.54 = 1.81`; `99.30 - 96.54 = 2.76` | **MATCH** |
| 34 | `tab:synthetic` | Encoder Real val `26.07 → 57.83 (+31.76)`; Test `42.37 → 78.08 (+35.71)` | `WORKLOG.md:187,205,220` | Exact match | **MATCH** |
| 35 | `tab:synthetic` | Reranker Real val K20 `76.56 → 78.01 (+1.45)`; K50 `78.28 → 80.90 (+2.62)` | `WORKLOG.md:339` | Exact match (half B, 1,500 q split) | **MATCH** |
| 36 | `tab:synthetic` | Reranker Test: K20 `-1.41`, K20+match `-1.06`, K50+match `-0.93` | `WORKLOG.md:364,382` | `89.61-91.02`, `91.54-92.60`, `92.08-93.01` | **MATCH** |
| 37 | `tab:synthetic` cap | Lowercasing + windows: `+2.0` Real val, `+4.6` Syn val | `WORKLOG.md:187` | `26.07-24.11=+1.96`; `72.65-68.03=+4.62` | **MATCH** |
| 38 | `sec:synthetic` L246 | 60k queries, 1 pos + 7 neg; logit gap `2 → 37` (20 Syn val q) | `WORKLOG.md:337,348` | 60k, 1+7; K10 `2.1 → 37.0` | **MATCH** (WARN A-12) |
| 39 | `sec:synthetic` L248 | SMART Lab 8B reranker loses `0.23` mAP after LoRA | `arxiv/2610.31930.txt:519-524` | `94.4586 - 94.2240 = 0.2346` | **MATCH** |
| 40 | `sec:synthetic` L250 | SMART Lab frozen SigLIP2 `90.89`; our PAB2025 test `76.9` | `2610.31930.txt` Table 3; `WORKLOG.md:163` | `90.8875`; `76.89` | **MATCH** (FAIL A-03) |
| 41 | `sec:synthetic` L250 | FaLCon single retrievers `73–78`; ActPair fine-tuned SigLIP2 `81.7` | `2608.09474.txt` Tbl 3; `2608.23503.txt` Tbl 3 | `73.19–77.52`; `81.68` | **MATCH** |
| 42 | `sec:synthetic` L252 | Heads+CFs over plain DoRA: `+1.4` Test, `+2.5` Real val, `+2.6` Syn val | `WORKLOG.md:207,220-221` | `+1.39`, `+2.52`, `+2.62` | **MATCH** |
| 43 | `sec:matching` L257 | Paired Real val `2,128` q; rival R@1 `6.2% → 2.9%`; mAP `91.5 → 95.6` | `runs/twin/eval.txt:1,3-4` | `2,128` q; `6.20% → 2.91%`; `91.46 → 95.64` | **MATCH** (WARN A-11) |
| 44 | `sec:matching` L259 | Entropy weights change mAP by `0.06 to 0.22` | `runs/assign/phase4_summary.md:24` | `+0.06 to +0.22` (on 2B system) | **MATCH** (WARN A-11) |
| 45 | `fig:transfer` | All 6 rows (Real val CI vs Test delta) | `make_figures.py:39-46`, `WORKLOG*.md`, `claim_verify.md` | All 18 plotted numbers match logs | **MATCH** (FAIL A-05) |
| 46 | `sec:transfer` L265 | Second look: 40% unsure, `+1.4` 1f, `+1.0` holdout, `-0.15` Test | `WORKLOG.md:484,491-494` | `+1.42 [+0.85,+2.06]`, `+1.00 [+0.33,+1.75]`, `-0.15` | **MATCH** |
| 47 | `sec:transfer` L267 | Statement check: `-0.07 [-0.33,+0.13]` 1f; `-0.33 [-0.65,-0.07]` holdout; `+0.20` Test (21 changes) | `claim_verify.md:6,18`; `WORKLOG_origin_main.md:558-559` | Exact match | **MATCH** |
| 48 | `sec:transfer` L267 | Enlarged view (8B+2B): `+0.48 [-0.05,+1.09]` B; `+0.56 [+0.07,+1.12]` holdout | `WORKLOG_origin_main.md:536` | Exact match | **MATCH** |
| 49 | `sec:transfer` L269 | `92%` of Real val captions start with `"the image shows"` | `data/twin/twin.json`; `WORKLOG.md:201` | `1,951/2,128 = 91.7%`; log says `92%` | **MATCH** |
| 50 | `sec:errors` L275 | M5 Test counts: `1,857` R@1, `99` R@2–5, `22` lower/missing | `WORKLOG.md:475` | `1,857 + 99 + 11 + 11 = 1,978` | **MATCH** |
| 51 | `sec:errors` L306 | `87` errors (`58` in top-5, `39/87` color diff) | `WORKLOG_origin_main.md:543-545` | `87`, `58`, `39/87` (`45%`) | **MATCH** |
| 52 | `tab:failures` | 4 failure captions | `data/twin/twin.json` | All 4 found in dataset | **MATCH** (WARN A-16) |
| 53 | `sec:cost` L311 | Encoder `2.7 h`, A100, `20.3 GB`; 2B `39,560` pairs, `~45 min`, L4, `4.8 GB` | `WORKLOG.md:205,244` | `2 h 43 m`, `20.3 GB`; `39,560 × 68.6 ms = 45.2 min`, `4.8 GB` | **MATCH** |
| 54 | `sec:cost` L311 | \method `158,240` pairs (`118,680` 8B), `~5.5 h` on A40 | `1,978×80`, `1,978×60`; `WORKLOG_origin_main.md:530` | `158,240`, `118,680`, `~5.5 h` | **MATCH** |
| 55 | `sec:cost` L311 | **8B reranker on L4 peaks at `17.9 GB`** | Not found in logs/docs/code | — | **UNVERIFIED** (WARN A-08) |
| 56 | `sec:related` L327 | **Winner adapts retriever with DoRA on frozen backbone** | Not found in logs/docs/scratchpad | — | **UNVERIFIED** (WARN A-08) |
| 57 | `app:settings` L353 | DoRA r=16, a=32, last 6 blocks, 2 ep (3,124 steps), bs=128, lr=`1e-4`, λ1=λ2=0.5, m=0.25, τ=0.07, cos≥0.75 | `train.py:60-79`, `WORKLOG.md:180,194,205` | Exact match | **MATCH** |
| 58 | `app:settings` L355 | M5: `w=0.9, γ=0.5`; \method: `w=0.7, γ=(0.2,1.0,0.5)`; A ties `82.4/82.5`; `t=0.15, margin=1.5`; matching `k=10, τ=0.3, Δ0=3`; claims `0.25` | `WORKLOG_origin_main.md:526,535-536`, `m5_config.json`, `claim_verify.md:17` | Exact match (`82.43/82.51` → `82.4/82.5`) | **MATCH** |
| 59 | `app:settings` L357 | Reranker SFT: LoRA r=16, LM only, bs=16 (1+7) at 384 px, 3,750 steps, `3.5 h` H100 | `WORKLOG.md:337` | Exact match | **MATCH** |
| 60 | `app:parts` `tab:parts` | `70.64/56.40 → 83.78/74.67 → 85.15/76.93 → 88.75/83.20 → 88.97/83.07`; 1f no-2B `+0.05 [-0.32,+0.45]` | `WORKLOG.md:453-457,479` | Exact match | **MATCH** |
| 61 | `app:submissions` | 12 of 16 rows fully verified; **4 rows' R@5/R@10 (rows 6,7,12,13) missing from local logs** | `WORKLOG*.md` | See WARN A-08 | **PARTIAL / UNVERIFIED** |
| 62 | `app:negative` `tab:negative` | All 8 deltas & CIs (`+0.22`, `+0.57`, `-0.50`, `+0.06`, `-0.78`, `+0.25`, `-0.00`, `-0.09`); shortlist `+2.1` | `WORKLOG.md:305,404,422,520,538,546,590` | Exact match | **MATCH** |
| 63 | `app:matching` `tab:matching` | `75.31/85.31`, `76.71/84.72`, `76.75/85.58`, `77.73/85.79` & CIs | `literature_review_check_2026-12-27.md:12-17` | Exact match (short-list caveat!) | **MATCH** (WARN A-15) |

---

## Section-by-Section Review (ICML/NeurIPS Reviewer Lens)

### Abstract
- **Weaknesses (ranked):**
  1. Overclaims general rule ("depends on how well the model already works") from one reranker recipe with a 384→768 px mismatch (A-02).
  2. Omits that the reranker *improved* on Real val while dropping on Test — stating that upfront sharpens the tension and prevents surprise.
- **Strengths:**
  1. Crisp, concrete numbers (`78.08`, `96.54`, `94.24`, `96.74`, `2 of 6`).
  2. Remarkable scientific honesty ("do not count it as an improvement").

### 1. Introduction
- **Weaknesses:**
  1. Contribution 1 calls the 2-stage comparison "controlled" (A-02); Contribution 2 overstates Test-side stage isolation (A-14).
  2. Doesn't state how a practitioner determines which stage is "weak" without labeled target data.
- **Strengths:**
  1. Textbook `G.3` conflict framing with opposing published results (`SMART Lab` vs. `Xiilab`).
  2. Zero premature hyperparameters (`S.4`).

### 2. Task, Data and Evaluation Sets
- **Weaknesses:**
  1. `falling` drops to `2.4%` instead of actual `4.0%` (A-01).
  2. "keep 764 further videos as a holdout" is inaccurate (`300 + 764 = 1,064`, A-04).
  3. "Real val" covers 5 different splits later without explicit sub-labels (A-04).
  4. Near-duplicate metric (`16×16` gray cosine > 0.95) undefined (A-17).
- **Strengths:**
  1. Smart byte-level leakage audit catching 1,978/1,978 PAB2025-test → PAB2026-gallery overlap.
  2. Clear explanation of the 5-frames-per-video sibling bias motivating one-frame Real val.

### 3. Method (`sec:method`: Stages 1–3)
- **Weaknesses:**
  1. Reproducibility gaps (`S.5`): missing directional formulas for `L_act` and `L_KL`, missing price-step optimization / `none` slot / dual update, missing reranker prompt & raw-caption detail (A-09).
  2. `98.7%` top-50 recall attributed right after `0.6/0.4` weights, actually measured at equal weights (A-07).
  3. Uncited claim about contrastive embeddings relying on clothing/scene alone (A-13).
  4. Missing the concrete token-count figure (~70 visual tokens) explaining why upscaling matters (A-13).
- **Strengths:**
  1. Clean, intuitive decomposition across 3 visually distinct stages (`fig:pipeline`).
  2. Exact code-to-paper match verified for `eq:gs`, `eq:sim` (via `eval_stage1.py`), `eq:fuse` (via `m5.py`), and `eq:cost` (via `chsia.py`).

### 4. Experiments (`sec:experiments`)
- **Weaknesses:**
  1. **Sec. 4.2 (`sec:synthetic`)**: Unresolved 48.5 mAP gap vs. SMART Lab's 4-view frozen SigLIP2 without running 4-view (A-03); single-recipe reranker SFT lacks ablation of resolution vs. over-sharpening vs. ensembling (A-02); `2 → 37` omits `K=10` (A-12).
  2. **Sec. 4.4 (`sec:transfer`)**: `fig:transfer` rows 2 and 5 are confounded (A-05).
  3. **Sec. 4.1 (`sec:ladder`)**: "+1.4" for 2B pass on Real val omits that it is `+0.05 [-0.32,+0.45]` on one-frame Real val (A-10).
  4. **Sec. 4.5 (`sec:errors`)**: `tab:failures` shows 3 caption-noise items vs. 1 genuine model error (A-16).
  5. **Sec. 4.3 (`sec:matching`)**: "8B reranker alone" and entropy-weight range `0.06–0.22` need scope qualifiers (A-11).
  6. **Sec. 4.7 (`sec:cost`)**: `17.9 GB` L4 peak for 8B reranker is unverified in provided evidence (A-08).
- **Strengths:**
  1. Complete negative-result transparency (`statement check`, `second look`, `trained 2B`).
  2. Smart paired-Real-val experiment mimicking Test's 989 before/after video pairs.
  3. Fair framing of `tab:prior` ("context and not a controlled comparison").

### 5. Limitations
- **Weaknesses:**
  1. Omits Test-distribution inspection (`32% > 64 tok`, `median 296 px`), mixed K50 SFT cache, accidental duplicate `M5_zoom` submission, and `PAB2025 train` reuse note (A-06).
  2. Does not explicitly list the `384 → 768 px` reranker confound *here* (it is only in `sec:synthetic`).
- **Strengths:**
  1. Unusually candid about 16 Test submissions, FAQ 1 tension, post-hoc design decisions, dirty 8B-zoom ablation, unablated Stage-1 parts, and single-seed training.

### 6. Related Work
- **Weaknesses:**
  1. "the winner adapts its retriever with DoRA on a frozen backbone" is unverified in local evidence pack (A-08).
  2. Misses mentioning Xiilab's `0.0` weight on zero-shot 8B reranker and `phamduy2026protocol`'s overlap with PAB2025 test (A-17).
- **Strengths:**
  1. Properly placed before Conclusion (`S.8`), concise 3 `\paragraph{}` blocks (`S.9`), fair credit to prior work (`LightAIR`, `GradCO`, `qb-norm`, `DomainBed`, `Agreement-on-the-Line`).

### 7. Conclusion and Discussion (plus Team / LLM sections)
- **Weaknesses:**
  1. Minor: repeats the strong rule slightly too generally in line 334 ("worth avoiding where it is already strong").
  2. No brief Broader Impact / Ethics statement (A-19).
- **Strengths:**
  1. Strong reflection beyond the Abstract (`S.10`); actionable research takeaways on real validation design and minimal-edit synthetic attribute pairs.
  2. Explicit `Use of Language Models` disclosure (`LLM.2`).

### Appendix (A–E)
- **Weaknesses:**
  1. `app:settings` and `app:parts` never `\cref`-linked from main text (A-18).
  2. `app:negative` omits model names and COCO+Real val gallery details (A-15).
  3. `app:matching` omits the `2.3` candidates/query (`87%` GT kept) caveat on the `One` column (A-15).
  4. 4 rows' R@5/R@10 in `tab:submissions` not backed by local markdown logs (A-08).
- **Strengths:**
  1. `app:submissions` provides full submission transparency (rare in course and challenge papers alike).
  2. `app:parts` honestly exposes the 2B pass null result on one-frame Real val and the inconclusive price-step CI.
