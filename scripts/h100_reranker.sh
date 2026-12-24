#!/usr/bin/env bash
# Reranker fine-tuning driver for a single-GPU H100 box. Run from the repo root. Guide: docs/reranker_training.md
#   bash scripts/h100_reranker.sh setup             # pip deps
#   bash scripts/h100_reranker.sh fetch             # HF -> data/ (train zip 19.5 GB, mined embs, val tars, M2 ckpt)
#   bash scripts/h100_reranker.sh drive             # Drive work folder -> PAB2025 ucc, ucc cands, L4 base scores
#   bash scripts/h100_reranker.sh check             # data layout, GPU, PAB2025 ucc
#   bash scripts/h100_reranker.sh cands             # M2 Stage-1 top-50 on ucc (1,500 q) and top-20 on val_syn_18x
#   bash scripts/h100_reranker.sh smoke             # 30 steps on 1k anchors: speed, VRAM, resume
#   bash scripts/h100_reranker.sh train <name> [train_reranker.py args]
#   bash scripts/h100_reranker.sh eval <name> [adapter dir]   # base vs fine-tuned on ucc and val_syn_18x
# Needs HF_TOKEN (in .env or the environment) with access to tungnguyenlam/CVaicity.
# PAB2025 ucc is not on HF: `drive` gets it from DRIVE_FOLDER_URL (put it in .env, never commit it), or copy it
# to data/PAB2025 (annotation/test/ucc.json + ucc/<Class>/...) by hand.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
PY=${PY:-python}
MINED=data/mined/siglip2-so400m-384
M2=data/models/m2/checkpoint_latest.pt
UCC_N=${UCC_N:-1500}

case "${1:-}" in
  setup)
    $PY -m pip install -q -r requirements.txt
    $PY -m pip install -q -U "transformers>=4.57" peft accelerate safetensors gdown
    $PY -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))" ;;
  fetch)
    $PY - <<'EOF'
import os
from huggingface_hub import snapshot_download
tok = os.environ.get("HF_TOKEN")
snapshot_download("tungnguyenlam/CVaicity", repo_type = "dataset", local_dir = "data", token = tok, max_workers = 16,
                  allow_patterns = ["zips/train_coreset_200k.zip", "tars/val/*", "curated/val_syn_18x_manifest.json",
                                    "mined/siglip2-so400m-384/ids.json", "mined/siglip2-so400m-384/*_embs_fp16.npy",
                                    "mined/siglip2-so400m-384/counterfactual_index_merged.parquet"])
snapshot_download("tungnguyenlam/cvaicity-models", local_dir = "data/models", token = tok, allow_patterns = ["m2/*"])
EOF
    du -sh data/zips data/tars/val data/mined data/models ;;
  drive)
    $PY scripts/fetch_drive_work.py ;;
  check)
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
    ls -la data/zips/train_coreset_200k.zip $MINED/ids.json $MINED/img_embs_fp16.npy $MINED/txt_embs_fp16.npy \
       $MINED/counterfactual_index_merged.parquet data/curated/val_syn_18x_manifest.json $M2
    ls data/tars/val/*.tar | wc -l
    $PY - <<'EOF'
import json, os
p = "data/PAB2025/annotation/test/ucc.json"
if not os.path.exists(p):
    raise SystemExit(f"missing {p}: copy PAB2025 ucc first (see docs/reranker_training.md)")
rows = [json.loads(l) for l in open(p) if l.strip()]
miss = sum(not os.path.exists(f"data/PAB2025/{r['image']}") for r in rows)
print(f"ucc: {len(rows)} rows, {miss} missing images")
assert miss == 0
EOF
    ;;
  cands)
    mkdir -p runs/cands
    [ -f runs/cands/cands_ucc_n${UCC_N}_k50.json ] && echo "ucc cands exist, skipping" || \
    $PY scripts/dump_stage1_cands.py --dataset ucc --checkpoint $M2 --k 50 --n-queries "$UCC_N" \
      --pab-root data/PAB2025 --out runs/cands/cands_ucc_n${UCC_N}_k50.json --feat-cache runs/cands/img_ucc_m2.npz
    $PY scripts/dump_stage1_cands.py --dataset val_syn_18x --checkpoint $M2 --k 20 \
      --manifest data/curated/val_syn_18x_manifest.json --val-tar-dir data/tars/val \
      --out runs/cands/cands_val_syn_18x_k20.json --feat-cache runs/cands/img_val_syn_18x_m2.npz ;;
  smoke)
    rm -rf runs/m3ft_smoke
    $PY scripts/train_reranker.py --train-zip data/zips/train_coreset_200k.zip --mined-dir $MINED \
      --out-dir runs/m3ft_smoke --n-train 1000 --n-val 64 --max-steps 20 --warmup 5 --log-every 5 \
      --eval-every 20 --save-every 10 --no-merge "${@:2}" 2>&1 | tee runs/m3ft_smoke.log
    # resume check: 10 more steps from the step-20 checkpoint
    $PY scripts/train_reranker.py --train-zip data/zips/train_coreset_200k.zip --mined-dir $MINED \
      --out-dir runs/m3ft_smoke --n-train 1000 --n-val 64 --max-steps 30 --warmup 5 --log-every 5 \
      --eval-every 30 --save-every 30 "${@:2}" 2>&1 | tee -a runs/m3ft_smoke.log ;;
  train)
    name=$2; shift 2
    mkdir -p runs
    $PY scripts/train_reranker.py --train-zip data/zips/train_coreset_200k.zip --mined-dir $MINED \
      --out-dir "runs/$name" "$@" 2>&1 | tee -a "runs/$name.log" ;;
  eval)
    name=$2; ad=${3:-runs/$name/adapter_final}
    mkdir -p "runs/$name/eval_ucc"
    # REUSE_BASE=1: take the zero-shot ucc scores of the Colab L4 run instead of rescoring 75k pairs
    if [ "${REUSE_BASE:-0}" = 1 ] && [ -f runs/cands/rerank_ucc_base_l4_ms384.jsonl ] && \
       [ ! -f "runs/$name/eval_ucc/rerank_base_ms384.jsonl" ]; then
      cp runs/cands/rerank_ucc_base_l4_ms384.jsonl "runs/$name/eval_ucc/rerank_base_ms384.jsonl"
    fi
    $PY scripts/eval_reranker.py --cands runs/cands/cands_ucc_n${UCC_N}_k50.json --dataset ucc --pab-root data/PAB2025 \
      --models "base=Qwen/Qwen3-VL-Reranker-2B,ft=$ad" --k 50 --ks 10,20,30,50 \
      --cache-dir "runs/$name/eval_ucc" --report "runs/$name/eval_ucc/report.json" 2>&1 | tee "runs/$name/eval_ucc.log"
    $PY scripts/eval_reranker.py --cands runs/cands/cands_val_syn_18x_k20.json --dataset val_syn_18x \
      --val-tar-dir data/tars/val --models "base=Qwen/Qwen3-VL-Reranker-2B,ft=$ad" --k 20 --ks 10,20 \
      --cache-dir "runs/$name/eval_val" --report "runs/$name/eval_val/report.json" 2>&1 | tee "runs/$name/eval_val.log" ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
