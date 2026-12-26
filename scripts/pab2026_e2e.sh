#!/usr/bin/env bash
# PAB2026 end to end with the fine-tuned reranker: M2 Stage 1 -> SFT rerank -> M3 and M4 answer.zip files.
# Run from the repo root (needs the upstream M3/M4 scripts: rerank_stage2.py, eval_rerank.py, eval_assign.py).
#   bash scripts/pab2026_e2e.sh test      # PAB2026 test files -> data/audit (Drive file ids from scripts/kaggle_exp2_exp3_audit.py)
#   bash scripts/pab2026_e2e.sh fetch     # M2 checkpoint, SFT reranker, partial SFT cache from tungnguyenlam/cvaicity-m3
#   bash scripts/pab2026_e2e.sh check     # data/audit test files
#   bash scripts/pab2026_e2e.sh cands     # M2 top-50 for the 1,978 test queries (also writes the M2 answer.zip)
#   bash scripts/pab2026_e2e.sh rerank    # SFT reranker on the top-K (resumable cache)
#   bash scripts/pab2026_e2e.sh export    # M3 and M4 answer.zip for K20 and K (no GPU)
#   bash scripts/pab2026_e2e.sh all       # test fetch check cands rerank export
# Submit by hand: python scripts/submit_eval.py runs/<sub>/answer.zip --name <name>  (uses one submission each)
# Env: K (default 50), MAX_SIDE (768, as the 91.02 / 92.60 submissions), BS (16), HF_TOKEN in .env.
# Test files (not on HF): data/audit/gallery.zip (36,773 jpg, 1.07 GB), query_text.json, query_index.txt (1,978 q).
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
PY=${PY:-python}
K=${K:-50}
MAX_SIDE=${MAX_SIDE:-768}
BS=${BS:-16}
AUDIT=${AUDIT:-data/audit}
M2=runs/m2/checkpoint_latest.pt
SFT=${SFT:-models/qwen3-vl-reranker-2b-sft}
CANDS=runs/sub_m2_b1/cands_pab2026.json
CACHE=runs/rerank/pab2026_sft_ms${MAX_SIDE}.jsonl

test_files() {
  mkdir -p "$AUDIT"
  $PY -m pip -q install gdown >/dev/null 2>&1 || true
  # same Drive file ids as scripts/kaggle_exp2_exp3_audit.py and scripts/colab_exp2b_real_test.py
  for pair in query_text.json:1sVK8oixFVhoVXAgV5WQDkvr3-4V5WcSy query_index.txt:1t2obcgcDSlMLlOXU-XTUW_E7ZQem2iQj \
              gallery.zip:1CIug1obwpdJXMOPdbHyxZvkXCCnps7nI; do
    name=${pair%%:*}; id=${pair#*:}
    [ -s "$AUDIT/$name" ] || $PY -m gdown -q "$id" -O "$AUDIT/$name"
  done
}

fetch() {
  $PY - "$SFT" "$CACHE" "$MAX_SIDE" <<'EOF'
import os, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
sft, cache, side = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
tok = os.environ.get("HF_TOKEN")
hf_hub_download("tungnguyenlam/cvaicity-models", "m2/checkpoint_latest.pt", local_dir = "runs", token = tok)
d = snapshot_download("tungnguyenlam/cvaicity-models", allow_patterns = ["qwen3-vl-reranker-2b-sft/*"], token = tok)
if not Path(sft, "model.safetensors").exists():
    shutil.copytree(Path(d, "qwen3-vl-reranker-2b-sft"), sft, dirs_exist_ok = True)
# a teammate's partial SFT cache (same prompt, model and 768 px): reused pairs are skipped by rerank_stage2.py
if side == "768" and not cache.exists():
    p = hf_hub_download("tungnguyenlam/cvaicity-m3", "rerank/pab2026_sft_ms768.jsonl", token = tok)
    cache.parent.mkdir(parents = True, exist_ok = True)
    shutil.copy(p, cache)
print("fetched:", sft, cache if cache.exists() else "(no seed cache)")
EOF
}

check() {
  $PY - "$AUDIT" <<'EOF'
import json, sys, zipfile
from pathlib import Path
a = Path(sys.argv[1])
for f in ("gallery.zip", "query_text.json", "query_index.txt"):
    if not (a / f).exists():
        raise SystemExit(f"missing {a / f}: copy the PAB2026 test files there first")
q = [json.loads(l) for l in (a / "query_text.json").read_text().splitlines() if l.strip()]
idx = [l.strip() for l in (a / "query_index.txt").read_text().splitlines() if l.strip()]
g = [n for n in zipfile.ZipFile(a / "gallery.zip").namelist() if n.lower().endswith(".jpg")]
print(f"queries {len(q)}, query_index {len(idx)}, gallery {len(g)}")
assert {str(r["query_index"]) for r in q} == set(idx), "query_text and query_index disagree"
EOF
}

cands() {
  [ -f "$CANDS" ] && { echo "$CANDS exists, skipping"; return; }
  $PY scripts/predict_pab2026.py --checkpoint $M2 --beta 1.0 --out-dir runs/sub_m2_b1 --keep 50 \
    --query-text $AUDIT/query_text.json --query-index $AUDIT/query_index.txt --gallery-zip $AUDIT/gallery.zip
}

rerank() {
  $PY scripts/rerank_stage2.py --cands $CANDS --images zip:$AUDIT/gallery.zip --cache "$CACHE" --top-k "$K" \
    --model "$SFT" --max-side "$MAX_SIDE" --bs "$BS"
}

export_all() {
  # K20 (the setting of the 91.02 / 92.60 submissions) and K, never above the scored K
  for k in $( { [ "$K" -ge 20 ] && echo 20; echo "$K"; } | sort -un); do
    # M3: z(rerank) blend w 0.85, all queries (as the 91.02 submission)
    $PY scripts/eval_rerank.py export --cands $CANDS --cache "$CACHE" --query-index $AUDIT/query_index.txt \
      --budget 1.0 --k "$k" --w 0.85 --out-dir runs/sub_m3sft_k${k}_ms${MAX_SIDE} | tail -3
    # M4: CH-SIA on the fused z-blend, config of the 92.60 submission (scale-free, so SFT logits need no retune)
    $PY scripts/eval_assign.py export --cands $CANDS --cache "$CACHE" --query-index $AUDIT/query_index.txt \
      --k "$k" --w 0.7 --k-assign 10 --assign-score fused --temp 0.3 --slack 3.0 \
      --out-dir runs/sub_m4sft_k${k}_ms${MAX_SIDE} | tail -3
  done
  ls -la runs/sub_m3sft_*/answer.zip runs/sub_m4sft_*/answer.zip
}

case "${1:-}" in
  test) test_files ;;
  fetch) fetch ;;
  check) check ;;
  cands) cands ;;
  rerank) rerank ;;
  export) export_all ;;
  all) test_files; fetch; check; cands; rerank; export_all ;;
  *) sed -n '2,14p' "$0"; exit 1 ;;
esac
