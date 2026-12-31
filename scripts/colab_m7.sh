#!/usr/bin/env bash
# M7 GPU stages on Colab, unattended and resumable (finished outputs are skipped, the reranker appends per query).
#   bash scripts/colab_m7.sh setup|first|rerank     (T4: LOAD_8BIT=1)
# setup needs HF_TOKEN (gated ucc copy). first: M2, Qwen embedding, pool, Ops. rerank: 8B on pool_<ds>.json.
set -uo pipefail
cd "$(dirname "$0")/.."
O=runs/m7; M=/content/models; L=/content/logs; mkdir -p "$O" "$M" "$L" data/audit data/PAB2025/annotation/test
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 LOAD_8BIT=${LOAD_8BIT:-0}
W=$(nproc); DS=${DS:-"dev pab2026"}
say() { echo "[$(date -u +%H:%M:%S)] ## $*"; }
die() { say "FAILED: $*"; echo "$*" > "$L/FAILED_$CMD"; exit 1; }
get() { [ -f "$M/$2.ok" ] || { hf download "$1" --local-dir "$M/$2" > "$L/dl_$2.log" 2>&1 && touch "$M/$2.ok"; } || die "download $1"; }
imgs() { [ "$1" = dev ] && echo dir:data/dev/images || echo zip:data/audit/gallery.zip; }
CMD=$1; rm -f "$L/FAILED_$CMD" "$L/DONE_$CMD"
case $CMD in
setup)
  [ -f "$L/pip.ok" ] || { pip install -q "transformers==4.57.6" accelerate bitsandbytes scipy "peft==0.17.1" gdown pyarrow pyyaml qwen-vl-utils 2>&1 | tail -3; touch "$L/pip.ok"; }
  ( [ -s data/audit/gallery.zip ] || gdown -q 1CIug1obwpdJXMOPdbHyxZvkXCCnps7nI -O data/audit/gallery.zip ) & GAL=$!
  if [ ! -f data/PAB2025/annotation/test/ucc.json ]; then
    hf download hieuclc/public data/PAB2025/ucc.zip data/PAB2025/ucc.json --repo-type dataset --local-dir dl > /dev/null || die ucc
    python - <<'PY' || die unzip
import shutil, zipfile
z = zipfile.ZipFile("dl/data/PAB2025/ucc.zip"); z.extractall("data/PAB2025" if any(n.startswith("ucc/") for n in z.namelist()) else "data/PAB2025/ucc")
shutil.copy("dl/data/PAB2025/ucc.json", "data/PAB2025/annotation/test/ucc.json")
PY
  fi
  [ -f data/dev/dev.json ] || python scripts/build_real_dev.py || die dev
  wait $GAL; md5sum data/dev/dev.json; ls -la data/audit ;;
first)
  hf download tungnguyenlam/cvaicity-models m2/checkpoint_latest.pt --local-dir runs > /dev/null || die m2
  get Qwen/Qwen3-VL-Embedding-8B emb8
  for d in $DS; do
    say "$d: M2"; python scripts/m5_gpu.py m2sims --datasets "$d" --out-dir $O --workers $W || die "m2 $d"
    say "$d: Qwen embedding"; python scripts/embed_qwen3vl.py --model $M/emb8 --datasets "$d" --out-dir $O --workers $W --bs "${EBS:-16}" || die "emb $d"
    [ -f "$O/pool200_$d.json" ] || python scripts/m7.py pool --datasets "$d" --out-dir $O || die "pool $d"
    say "$d: Ops"; [ -f "$O/ops_$d.json" ] || python scripts/stage1_colqwen.py score --cands "$O/pool200_$d.json" --images "$(imgs "$d")" \
      --top-n 200 --emb-cache "$O/opsemb_$d" --out "$O/ops_$d.json" --workers $W --image-bs 16 || die "ops $d"
    [ -f "$O/pool_$d.json" ] || python scripts/m7.py pairs --datasets "$d" --out-dir $O --extra ops --k "${K:-20}" || die "pairs $d"
  done ;;
rerank) # JOBS="dev:rr8 dev:rr8s pab2026:rr8"; rr8s = stricter instruction
  get Qwen/Qwen3-VL-Reranker-8B rr8
  for j in $JOBS; do
    d=${j%%:*}; n=${j#*:}; I=(); [ "$n" = rr8s ] && I=(--instruct "$(cat scripts/m7_instruct.txt)")
    say "rerank $j"; python scripts/m5_gpu.py score --out-dir $O --workers $W --model $M/rr8 --max-tokens "${MAXTOK:-6000}" \
      "${I[@]}" --job "$d:$O/${n}_$d.jsonl:100:768" || die "rerank $j"
  done ;;
esac
say "DONE $CMD"; touch "$L/DONE_$CMD"
