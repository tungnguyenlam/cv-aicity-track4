#!/usr/bin/env bash
# Second look at the doubtful queries on one RunPod GPU, unattended; score files go to the network volume.
#   bash scripts/runpod_second_look.sh
# Needs on the volume: data/, models/Qwen3-VL-Reranker-8B, runs/m5/pool_{ucc,pab2026}@doubt.json (second_look.py select).
# The captioner is public, so it is fetched to the container disk while the reranker is already scoring.
set -uo pipefail
V=${V:-/workspace/aicity_t4}; L=${L:-/root/m5}; O=$V/runs/m5; SIDE=${SIDE:-768u}
cd "$(dirname "$0")/.."
mkdir -p "$L/data/PAB2025" "$L/models" "$V/logs"; rm -f "$O/SL_DONE" "$O/SL_FAILED"
export HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1
say() { echo "[$(date -u +%H:%M:%S)] ## $*"; }
die() { say "FAILED: $*"; echo "$*" > "$O/SL_FAILED"; exit 1; }
say "setup"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( mkdir -p "$L/data/audit"; cp "$V"/data/audit/* "$L/data/audit/" && cp -r "$V/data/PAB2025/annotation" "$L/data/PAB2025/" \
  && python3 - "$V/data/PAB2025/ucc.zip" "$L/data/PAB2025" <<'PY'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
z.extractall(sys.argv[2] if any(n.startswith("ucc/") for n in z.namelist()) else sys.argv[2] + "/ucc")
PY
) & CP=$!
# page-cache the reranker while pip runs, so loading it does not wait on the network volume
( cat "$V"/models/Qwen3-VL-Reranker-8B/*.safetensors > /dev/null ) &
pip install -q "transformers==4.57.6" accelerate scipy hf_transfer huggingface_hub pandas pyarrow pyyaml peft==0.17.1 2>&1 | tail -2
( hf download Qwen/Qwen3-VL-8B-Instruct --local-dir "$L/models/ins8" > "$L/ins8.log" 2>&1 && touch "$L/ins8.ok" ) &
wait $CP || die "copy data"
W=$(( $(nproc) > 16 ? 16 : $(nproc) ))
G="python scripts/m5_gpu.py score --data $L/data --out-dir $O --workers $W"
jobs_for() { echo "--job ucc@doubt:$O/$1_ucc.jsonl:10:$SIDE --job pab2026@doubt:$O/$1_pab2026.jsonl:10:$SIDE"; }
say "reranker 8B, images at $SIDE"
$G --model "$V/models/Qwen3-VL-Reranker-8B" $(jobs_for "up$SIDE") || die "reranker"
for _ in $(seq 300); do [ -f "$L/ins8.ok" ] && break; sleep 1; done
[ -f "$L/ins8.ok" ] || { tail -3 "$L/ins8.log"; die "download captioner"; }
say "caption likelihood 8B, images at $SIDE"
$G --scorer caption --model "$L/models/ins8" $(jobs_for "cap$SIDE") || die "caption"
say "DONE"; touch "$O/SL_DONE"
