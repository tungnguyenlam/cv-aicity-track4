#!/usr/bin/env bash
# M5 rebuilt from scratch + upscaled zoom views on one local GPU (no RunPod caches). Same steps as
# scripts/runpod_m5_zoom.sh; produced M5_zoom (server 96.54) on an A40 in ~6 h. Resumable; nothing is submitted.
#   R=<run folder> GPU=4 bash scripts/local_m5_zoom.sh
# R must hold data/audit (PAB2026 test files) and data/PAB2025 (ucc, from scripts/fetch_drive_work.py). The M2 checkpoint
# is read from runs/m2/checkpoint_latest.pt in the repo (hf_hub_download tungnguyenlam/cvaicity-models m2/checkpoint_latest.pt).
# Needs transformers==4.57.6 and the HF cache of Qwen3-VL-Embedding-8B, Qwen3-VL-Reranker-8B and -2B.
set -euo pipefail
R=${R:?set R to the run folder}; D=$R/data; O=$R/runs/m5; SIDE=768u
snap() { ls -d ~/.cache/huggingface/hub/models--Qwen--$1/snapshots/*/ | head -1; }
EMB8=$(snap Qwen3-VL-Embedding-8B); RR8=$(snap Qwen3-VL-Reranker-8B); RR2=$(snap Qwen3-VL-Reranker-2B)
export CUDA_VISIBLE_DEVICES=${GPU:-0} TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=${PY:-python}; W=${W:-16}
cd "$(dirname "$0")/.."; mkdir -p $O
say() { echo "[$(date +%H:%M:%S)] ## $*"; }
G="$PY scripts/m5_gpu.py score --data $D --out-dir $O --workers $W"

say "1 M2 sims"; $PY scripts/m5_gpu.py m2sims --data $D --out-dir $O --datasets ucc,pab2026 --workers $W
say "2 Qwen3-VL-Embedding-8B"; $PY scripts/embed_qwen3vl.py --model $EMB8 --data $D --datasets ucc,pab2026 --out-dir $O --workers $W
say "3 hybrid pool"; [ -f $O/pool_pab2026.json ] || $PY scripts/m5_gpu.py pool --data $D --out-dir $O --k 50
say "4 8B on the top-50"
[ -f $O/rr8_ucc.jsonl ] || $PY scripts/m5_gpu.py check --data $D --out-dir $O --datasets ucc --model $RR8 --limit 4
$G --model $RR8 --job ucc:$O/rr8_ucc.jsonl:50:768 --job pab2026:$O/rr8_pab2026.jsonl:50:768
say "5 top-10 and 2B"
if [ ! -f $O/pool_pab2026@top.json ]; then
  $PY scripts/eval_m5.py sweep --out-dir $O --cache rr8=$O/rr8_ucc.jsonl
  $PY scripts/m5_gpu.py top --data $D --out-dir $O --datasets ucc,pab2026 --k 50 --n-top 10
fi
$G --model $RR2 --job ucc@top:$O/rr2_ucc.jsonl:10:768 --job pab2026@top:$O/rr2_pab2026.jsonl:10:768
$PY scripts/eval_m5.py sweep --out-dir $O --cache rr8=$O/rr8_ucc.jsonl --refine rr2=$O/rr2_ucc.jsonl
$PY scripts/eval_m5.py export --out-dir $O --cache rr8=$O/rr8_pab2026.jsonl --refine rr2=$O/rr2_pab2026.jsonl --query-index $D/audit/query_index.txt --name m5
say "6 holdout ucc@h"
[ -f $O/pool_ucc@h.json ] || $PY scripts/second_look.py holdout --data $D --out-dir $O
$G --model $RR8 --job ucc@h:$O/rr8_ucc@h.jsonl:12:768
SETS="ucc pab2026 ucc@h"
say "7 zoom views ($SIDE)"
[ -f $O/pool_ucc@h@all.json ] || $PY scripts/second_look.py select --data $D --out-dir $O --datasets ${SETS// /,} --frac 1.0 --pool all
jobs_for() { for d in $SETS; do printf -- "--job %s@all:%s/%s_%s.jsonl:10:%s " "$d" "$O" "$1" "$d" "$SIDE"; done; }
$G --model $RR8 $(jobs_for "zoom8_$SIDE")
$G --model $RR2 $(jobs_for "zoom2_$SIDE")
say "8 eval (ucc-1f, 2B pass kept), holdout verify, export"
S="--data $D --out-dir $O --pool all --scores up8=$O/zoom8_$SIDE --scores up2=$O/zoom2_$SIDE --name m5zoom"
$PY scripts/second_look.py eval $S --rr2 keep
$PY scripts/second_look.py verify $S --datasets ucc@h
$PY scripts/second_look.py export $S --query-index $D/audit/query_index.txt
say "DONE: $O/sub_m5zoom/answer.zip"
