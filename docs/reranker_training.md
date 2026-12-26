# Reranker fine-tuning on H100 (M3-FT)

Instructions for the agent running on the H100 server. Read this file, `CLAUDE.md` and the last entries of
`WORKLOG.md` (`grep -n '^## ' WORKLOG.md | tail -15`) before starting. Do not read `WORKLOG.md` in full.

## Goal

Fine-tune `Qwen/Qwen3-VL-Reranker-2B` with LoRA on the PAB2026 train core-set, so that M3 (rerank of the
Stage-1 M2 top-K) beats the zero-shot reranker on the real-CCTV dev set (PAB2025 `ucc`). Keep the model size.

Why: the zero-shot reranker is now the bottleneck. On ucc (1,500 queries), M2 puts the ground truth in the
top-50 for 95.4% of queries, but M3 at K50 only reaches R@1 68.0. Prompt changes, aspect split and listwise
reranking gave no gain (see WORKLOG, 2026-12-23).

Reference numbers (Colab L4, 384 px, ucc first 1,500 queries, M3 = `z(rerank) + w_s1 * z(s1)`, `w_s1` picked
on half A, reported on half B):

| | K20 | K50 |
|---|---|---|
| M2 Stage 1 only, half-B mAP | 56.87 | 56.87 |
| M3 zero-shot, half-B mAP | 77.09 | 78.41 |
| M3 zero-shot, half-B R@1 | 67.07 | 68.00 |

PAB2026 eval-server: M3 (K20, 768 px) 91.02 mAP, M4 (M3 + CH-SIA) 92.60.

## What the code does

- `src/rerank/finetune.py`: data (core-set zip or tars), hard-negative mining, groups, LoRA model, loss,
  merge/export, `load_reranker()` (hub id, merged dir or adapter dir).
- `scripts/train_reranker.py`: training CLI (resumable from `--out-dir`).
- `scripts/eval_reranker.py`: base vs fine-tuned as M3 on a Stage-1 candidate file.
- `scripts/h100_reranker.sh`: driver (setup, fetch, drive, check, cands, smoke, train, eval).
- `scripts/fetch_drive_work.py`: Colab work folder (private HF copy or Drive) -> PAB2025 ucc + ucc candidates.
- `notebooks/drive_to_hf.ipynb`: Colab, Drive work folder -> `hieuclc/public` (gated) `data/`.
- `tests/test_rerank_finetune.py`: CPU tests (`python -m pytest -q tests/`).

Training example = a group: one caption, its own image (index 0) and `G - 1 = 7` negatives:
- 1 counterfactual twin (same scene, different action; from `counterfactual_index_merged.parquet`) with
  probability 0.5,
- 1 random image,
- the rest from the anchor's hard pool: the frozen SigLIP2 caption -> image top-32 on the 200k core-set,
  without candidates whose caption (cos >= 0.9) or image (cos >= 0.97) is nearly the same as the anchor's.

Loss: softmax cross-entropy over the group's `yes - no` logits (positive first). Prompt and score are exactly
the M3 ones (`DEFAULT_RERANK_INSTRUCT`, last hidden state times `w_yes - w_no`), so the output model is a
drop-in replacement. Images get a CCTV-style degradation (downscale, JPEG, sometimes gray) with p = 0.5.
LoRA r16 / alpha 32 on all language-model projections; the vision tower is frozen unless `--lora-vision`.

Defaults: 60,000 train anchors, 500 val anchors (fixed groups of 16), 4 groups x 4 accumulation = 16 groups
(128 pairs) per optimizer step, 1 epoch = 3,750 steps, lr 1e-4, 100 warmup steps, cosine decay.

Checked locally (A40 shared, tiny data): forward/backward, checkpoint + resume, merge, adapter vs merged scores
identical, eval script end to end, 52 unit tests pass. Not checked: real hard pools, speed on H100, any metric.

## Steps

Run from the repo root. Put two lines in `.env` (gitignored; never commit either value):
```
HF_TOKEN=hf_...                      # access to tungnguyenlam/CVaicity
HF_WORK_REPO=hieuclc/public  # gated HF copy of the Drive work folder in data/ (preferred)
# DRIVE_FOLDER_URL=https://drive.google.com/drive/folders/...   # fallback; the user gives this link privately
```

1. `bash scripts/h100_reranker.sh setup`
2. `bash scripts/h100_reranker.sh fetch` (about 22 GB: train zip 19.5 GB, mined embeddings, val tars, M2).
3. `bash scripts/h100_reranker.sh drive` (about 380 MB download, see "Google Drive work folder" below):
   PAB2025 ucc into `data/PAB2025/`, the ucc M2 candidates and the zero-shot L4 scores into `runs/cands/`.
4. `bash scripts/h100_reranker.sh check`: expect `ucc: 5320 rows, 0 missing images`.
5. `bash scripts/h100_reranker.sh cands`: M2 top-20 for val_syn_18x. The ucc top-50 file comes from Drive
   and is skipped; if it is missing, it is recomputed and the log line `stage1 mAP 58.93  R@1 43.47
   R@50 95.40` must match the Colab run.
6. `bash scripts/h100_reranker.sh smoke`: 20 steps, then a 10-step resume. Read `s/step` and `vram` from
   `runs/m3ft_smoke.log` and work out the time of the full run (`3,750 x s/step`). If memory is short,
   lower `--groups-per-step` and raise `--grad-accum` (same product), or add `--grad-ckpt`.
7. Full run, in `tmux` or `nohup` so it survives a disconnect:
   ```
   bash scripts/h100_reranker.sh train m3ft_r16 --keep-ckpts 0
   ```
   Rerunning the same command resumes from the last checkpoint (every 250 steps). Watch `val` lines in
   `runs/m3ft_r16.log`: step 0 is the base model, later steps must beat it. If you have a private HF model
   repo the token can write to, add `--hub-repo <user>/<repo>` to mirror adapters (never a public repo).
8. `bash scripts/h100_reranker.sh eval m3ft_r16`: scores base and fine-tuned on ucc (1,500 x 50 pairs each)
   and val_syn_18x, prints one table per dataset, writes `runs/m3ft_r16/eval_*/report.json`.
   `REUSE_BASE=1 bash scripts/h100_reranker.sh eval m3ft_r16` takes the base-model ucc scores from the
   Colab L4 run (all 75,000 pairs present) instead of rescoring them; L4 vs H100 scores differ by about 0.07
   logit. Rescore the base once on the H100 before a final report.
   To evaluate an intermediate checkpoint (results go to `runs/m3ft_r16_s1500/`):
   `bash scripts/h100_reranker.sh eval m3ft_r16_s1500 runs/m3ft_r16/ckpt/step_001500`.
   The base scores are cached per folder; copy `runs/m3ft_r16/eval_*/rerank_base_ms384.jsonl` into the new
   folder's `eval_*` to skip rescoring the base model.

Decision rule (ucc half B, K50, the `B_mAP` column): fine-tuned must beat base by at least 1.0 mAP, and
val_syn_18x must not drop. Choose checkpoints and settings on half A (`A_mAP`) only; half B is the report.

## Google Drive work folder

The Colab notebooks (`notebooks/rerank_v2_colab.ipynb`, `notebooks/rerank_k_instruct_colab.ipynb`) wrote
everything to `MyDrive/cvaicity_rerank_v2/`. `notebooks/drive_to_hf.ipynb` (run on Colab) copies the needed
files into `data/` of the HF dataset repo `hieuclc/public` (gated, manual review); it refuses to put ucc
data into a repo that is public and not gated. The HF account of the server token must be approved there. `scripts/fetch_drive_work.py` then downloads `data/*` with `HF_TOKEN` (`HF_WORK_REPO`) and
copies what the H100 run needs. Fallback: `DRIVE_FOLDER_URL` downloads the Drive folder with `gdown` into
`data/drive_work/` (needs "anyone with the link" sharing; the link is never written into the repo).
Never upload ucc data, ucc captions (`cands_*.json`, `parse_ucc.jsonl`) or other PAB2025 files to a repo that
is public without gating.

| Drive file | What it is | Used on H100 |
|---|---|---|
| `PAB2025/ucc.zip`, `PAB2025/ucc.json` | PAB2025 ucc: 5,320 real CCTV frames (UCF-Crime, 320x240) and captions. Research-only: never upload it, never push it | yes: `data/PAB2025/ucc/<Class>/`, `data/PAB2025/annotation/test/ucc.json` |
| `cands_ucc_n1500_k50.json` | M2 Stage-1 top-50 (`ids`, `s1`, `gt_id`, `gt_rank`) for ucc queries 0-1,499 | yes: `runs/cands/` |
| `img_ucc_m2.npz` | M2 gallery features of the 5,320 ucc frames | yes: `runs/cands/` (skips re-encoding) |
| `rerank_ucc_full_ms384.jsonl` | zero-shot reranker (M3 instruct, 384 px) on those 1,500 x 50 pairs | optional: `runs/cands/rerank_ucc_base_l4_ms384.jsonl`, `REUSE_BASE=1` |
| `rerank_ucc_i{1,2,3,4}_*_ms384.jsonl` | other instructs, first 500 q x 20 (i2 on 1,500 x 50) | no (instruct study) |
| `rerank_ucc_app_ms384.jsonl`, `rerank_ucc_act_ms384.jsonl`, `parse_ucc.jsonl`, `listwise_ucc_n1500_ms384_n5.jsonl`, `cands_ucc_n1500_ms384.json` | rerank v2 study (aspect split, query parses, listwise, K20 candidates with e_app / e_act) | no |
| `report_ucc_n1500_ms384.json`, `report_k_instruct_n1500.json` | summaries of the two Colab studies (numbers in WORKLOG 2026-12-23) | no |
| `cv-aicity-track4_rerank_v2.zip` | old code snapshot used by the notebooks | no (this repo is newer) |

Cache formats: rerank JSONL lines are `{query_id, gallery_id, logit, prob, yes_logit, no_logit, model_id}`;
ucc `query_id` is the row index of `ucc.json` as a string, `gallery_id` its `image` path (`ucc/Abuse/0_1.jpg`).
Candidate files are `{"dataset", "k", "config", "queries": [{query_id, caption, gt_id, gt_rank, ids, s1}]}`.

## If it does not help

- val accuracy rises but ucc falls: overfitting to synthetic images. Evaluate earlier checkpoints, try
  `--lr 5e-5`, `--aug-prob 0.8`, or fewer steps.
- val accuracy does not rise above step 0: check `hard_pool_stats.json` (pool filled, guard counts) and
  the `margin` in the log; try `--tau 0.5` or `--group-size 16`.
- Next ablations in order: `--lora-vision`; `--n-train 0` (all ~199k anchors, about 3.3x longer);
  `--max-side 768` for training (PAB2026 M3 uses 768 px at test time; slower).

## Report and bookkeeping

- Append one entry to the bottom of `WORKLOG.md` per run with `cat >>` (format in `CLAUDE.md`): run name,
  config delta, s/step, VRAM, wall time, val acc/MRR at step 0 and the end, the eval tables (ucc K20/K50 B_mAP
  and B_R@1 for base and fine-tuned, val_syn_18x), and what it rules in or out.
- Do not commit or push unless the user asks. Never commit data, checkpoints, `.env` or any Drive link.
- Keep `runs/<name>/adapter_final/` (about 70 MB) and `merged/` (about 4.3 GB) for the PAB2026 test run.
  Rescoring the PAB2026 test set (768 px) needs the Phase 3-4 M3/M4 scripts, which are not in this repo yet:
  stop after the ucc / val_syn_18x evaluation and report.

## PAB2026 end to end (submission files)

Needs the upstream M3/M4 scripts: merge `origin/main` into this branch first (`git merge origin/main`, no
conflicts). Then, from the repo root:

```
bash scripts/pab2026_e2e.sh all        # test files, models, M2 top-50, SFT rerank K50 at 768 px, exports
```

Steps: `test` (PAB2026 query_text.json, query_index.txt, gallery.zip via the Drive file ids already in
`scripts/kaggle_exp2_exp3_audit.py`), `fetch` (M2, `tungnguyenlam/cvaicity-models/qwen3-vl-reranker-2b-sft`, and
the teammate's partial 768 px SFT cache `tungnguyenlam/cvaicity-m3/rerank/pab2026_sft_ms768.jsonl`, whose pairs are
skipped), `cands` (`predict_pab2026.py`, M2 beta 1, top-50), `rerank` (`rerank_stage2.py --model <sft> --top-k 50
--max-side 768`), `export` (M3 `w 0.85` and M4 = CH-SIA on the fused z-blend with the 92.60 config: `w 0.7,
k_assign 10, temp 0.3, slack 3.0`; K20 and K50 each). Outputs: `runs/sub_m3sft_k{20,50}_ms768/answer.zip`,
`runs/sub_m4sft_k{20,50}_ms768/answer.zip`. Do not submit: the user submits (4 per day).
