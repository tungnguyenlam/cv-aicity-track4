#!/usr/bin/env bash
# Phase 3 (M3: Qwen3-VL-Reranker-2B over M2 Stage-1 candidates) driver for a Colab GPU VM, from the repo root.
#   bash scripts/colab_phase3.sh fetch      # HF -> val tars + manifest + M2 checkpoint; unpack uploaded chunks
#   bash scripts/colab_phase3.sh cands      # M2 (beta 1, lower, B1) top-50 candidate dumps: val_syn_18x, ucc, pab2026
#   bash scripts/colab_phase3.sh rerank [K] # score top-K (default 10) of every query on all tiers (resumable)
#   bash scripts/colab_phase3.sh res_probe  # first 300 val + ucc queries at max_side 768 (vs 384 default)
# Needs HF_TOKEN in .env. Uploaded beforehand: upload/audit.tar.part-* (gallery.zip, query files) and
# upload/ucc.tar.part-* (data/PAB2025/ucc + annotation/test/ucc.json).
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
CKPT=runs/m2/checkpoint_latest.pt
HUB=tungnguyenlam/cvaicity-m3

case "${1:-}" in
  fetch)
    python - <<'EOF'
import os
from huggingface_hub import hf_hub_download, snapshot_download
tok = os.environ.get("HF_TOKEN")
snapshot_download("tungnguyenlam/CVaicity", repo_type="dataset", local_dir="data", token=tok,
                  allow_patterns=["tars/val/*", "curated/val_syn_18x_manifest.json"], max_workers=16)
hf_hub_download("tungnguyenlam/cvaicity-models", "m2/checkpoint_latest.pt", local_dir="runs", token=tok)
EOF
    for t in audit ucc; do
      if ls upload/$t.tar.part-* >/dev/null 2>&1; then cat upload/$t.tar.part-* | tar -x -C . && rm -f upload/$t.tar.part-*; fi
    done
    pip -q install qwen-vl-utils >/dev/null 2>&1 || true
    ls -la data/audit data/PAB2025/annotation/test runs/m2; du -sh data/tars/val data/PAB2025/ucc ;;
  cands)
    python scripts/eval_stage1.py --checkpoint "$CKPT" --name m2 --datasets val_syn_18x,ucc --betas 1.0 \
      --text-variants lower --dump-topk 50 --dump-beta 1.0 --bs 128 --workers 8
    python scripts/predict_pab2026.py --checkpoint "$CKPT" --beta 1.0 --out-dir runs/sub_m2_b1 --keep 50 ;;
  rerank)
    K=${2:-10}
    python scripts/rerank_stage2.py --cands runs/sub_m2_b1/cands_pab2026.json --images zip:data/audit/gallery.zip \
      --cache runs/rerank/pab2026_ms384.jsonl --top-k "$K" --hub-repo $HUB
    python scripts/rerank_stage2.py --cands runs/eval_stage1/m2/cands_val_syn_18x.json --images tar:data/tars/val \
      --cache runs/rerank/val_syn_18x_ms384.jsonl --top-k "$K" --hub-repo $HUB
    python scripts/rerank_stage2.py --cands runs/eval_stage1/m2/cands_ucc.json --images dir:data/PAB2025 \
      --cache runs/rerank/ucc_ms384.jsonl --top-k "$K" --hub-repo $HUB ;;
  res_probe)
    python scripts/rerank_stage2.py --cands runs/eval_stage1/m2/cands_val_syn_18x.json --images tar:data/tars/val \
      --cache runs/rerank/val_syn_18x_ms768.jsonl --top-k 10 --max-side 768 --bs 16 --limit-queries 300 --hub-repo $HUB
    python scripts/rerank_stage2.py --cands runs/eval_stage1/m2/cands_ucc.json --images dir:data/PAB2025 \
      --cache runs/rerank/ucc_ms768.jsonl --top-k 10 --max-side 768 --bs 16 --limit-queries 300 --hub-repo $HUB ;;
  *) echo "usage: $0 fetch|cands|rerank [K]|res_probe"; exit 1 ;;
esac
