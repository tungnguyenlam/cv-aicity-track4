#!/usr/bin/env bash
# Claim verification on top of M5_zoom (scripts/claim_verify.py), after scripts/local_m5_zoom.sh with the same R.
# Produced M5zoom_claims (server 96.74) on an A40: claims ~3 min (vLLM), 8B on ~113k statement pairs ~2.2 h.
#   R=<run folder> GPU=4 VLLM_PY=<python of an env with vllm> bash scripts/local_m5_claims.sh
# Nothing is submitted.
set -euo pipefail
R=${R:?set R to the run folder}; D=$R/data; O=$R/runs/m5
RR8=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-VL-Reranker-8B/snapshots/*/ | head -1)
export CUDA_VISIBLE_DEVICES=${GPU:-0} TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=${PY:-python}; VL=${VLLM_PY:-python}
cd "$(dirname "$0")/.."
say() { echo "[$(date +%H:%M:%S)] ## $*"; }
CV="scripts/claim_verify.py --out-dir $O"
G="$PY scripts/m5_gpu.py score --data $D --out-dir $O --workers ${W:-16} --model $RR8"
say "top-5 under M5_zoom"; $PY $CV topk
say "claims (Qwen3-8B, vLLM)"; $VL $CV claims
say "claim pools"; $PY $CV pool
say "8B on the claims (one process: two 8B processes on one GPU are slower)"
$G --job ucc@claims:$O/claim8_ucc.jsonl:5:768 --job ucc@h@claims:$O/claim8_ucc@h.jsonl:5:768 --job pab2026@claims:$O/claim8_pab2026.jsonl:5:768
$PY $CV agg
say "eval (ucc-1f half A, holdout)"; $PY $CV eval
$PY $CV export --query-index $D/audit/query_index.txt
say "DONE: $O/sub_m5claims/answer.zip"
