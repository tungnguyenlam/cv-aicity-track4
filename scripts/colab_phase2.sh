#!/usr/bin/env bash
# Phase 2 driver for a Colab L4 VM. Run from the repo root on the VM (/content/repo).
#   bash scripts/colab_phase2.sh fetch            # HF -> data/ (val tars, train tars, mined embs, manifests)
#   bash scripts/colab_phase2.sh eval_frozen      # Gate 1: B0/B1 (raw vs lower) on val_syn_18x + ucc
#   bash scripts/colab_phase2.sh smoke            # 30-step train of vanilla_dora and wise_ortho_dora (VRAM/NaN)
#   bash scripts/colab_phase2.sh train <mode> <run_name> [extra train.py args]
# Needs HF_TOKEN in .env. PAB2025 ucc (not on HF) must be uploaded to data/PAB2025 beforehand.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
MINED=data/mined/siglip2-so400m-384
COMMON=(--tar-dir data/tars/train --counterfactual-parquet "$MINED/counterfactual_index_merged.parquet"
        --frozen-img-embs "$MINED/img_embs_fp16.npy" --frozen-txt-embs "$MINED/txt_embs_fp16.npy"
        --frozen-ids-json "$MINED/ids.json" --dtype bfloat16 --num-workers 8)

case "${1:-}" in
  fetch)
    python - <<'EOF'
import os
from huggingface_hub import snapshot_download
snapshot_download("tungnguyenlam/CVaicity", repo_type="dataset", local_dir="data", token=os.environ.get("HF_TOKEN"),
                  allow_patterns=["tars/val/*", "tars/train/*", "mined/siglip2-so400m-384/*", "curated/val_syn_18x_manifest.json"],
                  max_workers=16)
EOF
    du -sh data/tars/* data/mined ;;
  eval_frozen)
    python scripts/eval_stage1.py --datasets val_syn_18x,ucc --out-dir runs/eval_stage1 --bs 128 --workers 8 ;;
  smoke)
    for mode in vanilla_dora wise_ortho_dora; do
      python -m src.models.train --mode "$mode" "${COMMON[@]}" --output-dir "runs/smoke_$mode" \
        --max-steps 30 --log-every 5 --save-every 30 "${@:2}" 2>&1 | tee "runs/smoke_$mode.log"
    done ;;
  train)
    mode=$2; name=$3; shift 3
    python -m src.models.train --mode "$mode" "${COMMON[@]}" --output-dir "runs/$name" "$@" 2>&1 | tee -a "runs/$name.log" ;;
  *) echo "usage: $0 fetch|eval_frozen|smoke|train <mode> <name> [args]"; exit 1 ;;
esac
