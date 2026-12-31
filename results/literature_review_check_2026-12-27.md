# Check of the Gemini literature review against primary sources (2026-12-27)

Sources read directly: AI City 2026 Track 4 page and FAQ; repos `aiclub-uit/aicity2026-track4` (#3) and
`xiilab/aic26_xiilab.aipex_track4` (#1); arXiv 2610.31930 (SMART Lab) and 2608.23503 (ActPair). Other papers in the
review (BandRank, CORE, SieveVL, WiSE/keep-loss, lychee, FaLCon, SCOUT) were not checked.

## Matching rules on identical scores (CPU)

M2 candidates + Qwen3-VL-Reranker-2B at 384 px on ucc. Every setting is picked on half A (split by video); half B is
reported. Brackets: 95% bootstrap CI over videos. The #1 and #3 rules were re-implemented from their code and docs.

| Rule | ucc all frames, top 20 (750 q) mAP / R@1 | vs ours | one-frame ucc, short list (2,640 q) mAP / R@1 | vs ours |
|---|---|---|---|---|
| no matching | 75.31 / 65.33 | -2.42 [-4.02, -0.86] | 85.31 / 83.71 | -0.48 [-0.83, -0.19] |
| ours (CH-SIA) | 77.73 / 69.33 | 0 | 85.79 / 84.66 | 0 |
| #1: greedy by confidence, our fused score | 76.71 / 67.60 | -1.02 [-2.76, +0.81] | 84.72 / 82.50 | -1.07 [-1.41, -0.74] |
| #3: SCA + slack assignment, our fused score | 76.75 / 68.27 | -0.98 [-2.27, +0.27] | 85.58 / 84.28 | -0.21 [-0.44, +0.02] |
| #3 full: raw logit + rank prior + SCA + assignment | 76.28 / 68.13 | -1.45 [-3.19, +0.20] | 85.78 / 84.66 | -0.01 [-0.26, +0.23] |

Limits: 2B scores, not the 8B scores of M5 (those are on the RunPod volume); the one-frame lists hold only 2.3
candidates per query (GT kept for 87%); the M5 price step was not part of the test.

## Claims in the review that the sources contradict

- "Our matching is soft, the #3 team's is hard." CH-SIA already solves an exact min-cost matching with slack.
- "The #1 weights are not published." They are in `tools/ensemble/weights/final.json`: first stage 0.55,
  InternVL3.5-30B fine-tuned 0.7, Pixtral-12B zero-shot 0.4, Qwen3-VL-Reranker-2B fine-tuned 0.2, Llama-3.2-11B 0.1,
  **Qwen3-VL-Reranker-8B 0.0**. Ovis and jina are only used in the tail clean-up. Their weight search on UCC alone
  gives Pixtral 0.0; on RSTPReid alone 0.8.
- "#1 trains with DPO, whose KL term keeps the model near the base." The loss is a plain pairwise
  `-logsigmoid(chosen - rejected)` with no reference model.
- "ActPair's pairwise numbers are cut off." Table 5, challenge set: no reranking 84.48 mAP / 75.73 R@1, pointwise
  87.70 / 80.13, pairwise 90.14 / 84.88. The baseline is Qwen3.5-9B pointwise, not Qwen3-VL-Reranker-8B.

## Confirmed

- Track 4 FAQ 1: using the test set for validation "even without using ground-truth labels" is not permitted, and any
  use of test set outputs for model selection, threshold tuning, ensemble selection or post-processing adjustment is
  prohibited. Matching across queries is not mentioned; #1 and #3 both publish it as part of their method.
- SMART Lab Table 6: zero-shot 8B 94.4586 mAP, LoRA-adapted 94.2240, 30B MoE 94.1422.
- #3 uses the same zero-shot 8B reranker as M5, three late-interaction retrievers and a stricter instruction. All its
  choices were made on PAB2025 test, whose 1,978 images are the PAB2026 answers (our audit, 2026-12-10), so its
  ablation gains are not independent evidence.
