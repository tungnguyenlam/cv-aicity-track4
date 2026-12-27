#!/usr/bin/env bash
# Holdout part of the second look: starts by itself when runpod_second_look.sh is done, so the GPU does not wait.
set -uo pipefail
V=${V:-/workspace/aicity_t4}; L=${L:-/root/m5}; O=$V/runs/m5; SIDE=${SIDE:-768u}
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
say() { echo "[$(date -u +%H:%M:%S)] ## $*"; }
die() { say "FAILED: $*"; echo "$*" > "$O/SLH_FAILED"; exit 1; }
rm -f "$O/SLH_DONE" "$O/SLH_FAILED"
until [ -f "$O/SL_DONE" ]; do [ -f "$O/SL_FAILED" ] && die "main run failed"; sleep 1; done
G="python scripts/m5_gpu.py score --data $L/data --out-dir $O --workers 8"; R8=$V/models/Qwen3-VL-Reranker-8B
run() {  # $1 = holdout name (ucc@s: PAB2026-like wording, ucc@h: original wording)
  say "$1: first pass"; $G --model "$R8" --job "$1:$O/rr8_$1.jsonl:12:768" || die "$1 first pass"
  python scripts/second_look.py select --out-dir "$O" --datasets "$1" || die "$1 select"
  say "$1: caption at $SIDE"
  $G --scorer caption --model "$L/models/ins8" --job "$1@doubt:$O/cap${SIDE}_$1.jsonl:10:$SIDE" || die "$1 caption"
  say "$1: reranker at $SIDE"; $G --model "$R8" --job "$1@doubt:$O/up${SIDE}_$1.jsonl:10:$SIDE" || die "$1 reranker"
}
say "rewrite captions"; python scripts/restyle_holdout.py --out-dir "$O" --model "$L/models/ins8" || die "restyle"
run ucc@s
[ -f "$O/SKIP_H" ] || run ucc@h
say "DONE"; touch "$O/SLH_DONE"
