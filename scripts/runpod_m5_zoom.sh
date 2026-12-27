#!/usr/bin/env bash
# M5 + zoom on one RunPod GPU, unattended: the top-10 of EVERY query (not only the unsure 40% of M6) is scored again on
# the upscaled image (small images enlarged to 768, "768u") by the 8B and by the 2B reranker; the weights of these two
# views are picked on ucc-1f half A with M5's own 2B pass kept, so the only change vs M5 is the added zoom views.
#   bash scripts/runpod_m5_zoom.sh            # SKIP_H=1 skips the two holdouts
# Needs on the volume: data/, models/Qwen3-VL-Reranker-8B, runs/m5 of M5 (pool_*.json, rr8_*.jsonl, rr2_*.jsonl,
# m5_config.json; for the holdouts pool_ucc@{h,s}.json and rr8_ucc@{h,s}.jsonl). Nothing is submitted.
set -uo pipefail
V=${V:-/workspace/aicity_t4}; L=${L:-/root/m5}; O=$V/runs/m5; SIDE=${SIDE:-768u}
cd "$(dirname "$0")/.."
mkdir -p "$L/data/PAB2025" "$L/models" "$V/logs"; rm -f "$O/ZOOM_DONE" "$O/ZOOM_FAILED"
export HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1
say() { echo "[$(date -u +%H:%M:%S)] ## $*"; }
die() { say "FAILED: $*"; echo "$*" > "$O/ZOOM_FAILED"; exit 1; }
say "setup"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( mkdir -p "$L/data/audit"; cp "$V"/data/audit/* "$L/data/audit/" && cp -r "$V/data/PAB2025/annotation" "$L/data/PAB2025/" \
  && python3 - "$V/data/PAB2025/ucc.zip" "$L/data/PAB2025" <<'PY'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
z.extractall(sys.argv[2] if any(n.startswith("ucc/") for n in z.namelist()) else sys.argv[2] + "/ucc")
PY
) & CP=$!
( cat "$V"/models/Qwen3-VL-Reranker-8B/*.safetensors > /dev/null ) &
pip install -q "transformers==4.57.6" accelerate scipy hf_transfer huggingface_hub pandas pyarrow pyyaml peft==0.17.1 2>&1 | tail -2
# the 2B of M5's 2B pass: the volume copy if there is one, else the public checkpoint
R2=${R2:-$V/models/Qwen3-VL-Reranker-2B}
if [ ! -d "$R2" ]; then
  R2=$L/models/rr2; hf download Qwen/Qwen3-VL-Reranker-2B --local-dir "$R2" > "$L/rr2.log" 2>&1 || die "download 2B"
fi
wait $CP || die "copy data"

SETS="ucc pab2026"
if [ -z "${SKIP_H:-}" ]; then
  for h in ucc@s ucc@h; do [ -f "$O/rr8_$h.jsonl" ] && SETS="$SETS $h"; done
fi
say "top-10 of every query (M5 order): $SETS"
python scripts/second_look.py select --out-dir "$O" --datasets "${SETS// /,}" --frac 1.0 --pool all || die "select"

# M6 already scored the unsure 40% with the 8B at the same size: copy those pairs first (same model, same view)
for d in $SETS; do
  [ -f "$O/up${SIDE}_$d.jsonl" ] && [ ! -f "$O/zoom8_${SIDE}_$d.jsonl" ] && cp "$O/up${SIDE}_$d.jsonl" "$O/zoom8_${SIDE}_$d.jsonl"
done
W=$(( $(nproc) > 16 ? 16 : $(nproc) ))
G="python scripts/m5_gpu.py score --data $L/data --out-dir $O --workers $W"
jobs_for() { for d in $SETS; do printf -- "--job %s@all:%s/%s_%s.jsonl:10:%s " "$d" "$O" "$1" "$d" "$SIDE"; done; }
say "reranker 8B, images at $SIDE"
$G --model "$V/models/Qwen3-VL-Reranker-8B" $(jobs_for "zoom8_$SIDE") || die "reranker 8B"
say "reranker 2B, images at $SIDE"
$G --model "$R2" $(jobs_for "zoom2_$SIDE") || die "reranker 2B"

S="--out-dir $O --pool all --scores up8=$O/zoom8_$SIDE --scores up2=$O/zoom2_$SIDE --name m5zoom"
say "pick the view weights on ucc-1f half A (M5's 2B pass kept)"
python scripts/second_look.py eval $S --rr2 keep || die "eval"
for h in ucc@s ucc@h; do
  case " $SETS " in *" $h "*) python scripts/second_look.py verify $S --datasets "$h" || die "verify $h";; esac
done
say "export PAB2026 (not submitted)"
python scripts/second_look.py export $S --query-index "$L/data/audit/query_index.txt" || die "export"
say "DONE: $O/m5zoom_report.md, $O/sub_m5zoom/answer.zip"; touch "$O/ZOOM_DONE"
