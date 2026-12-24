#!/usr/bin/env python3
"""Download the Colab rerank work folder and lay its files out for the H100 scripts.

Two sources, the first one given wins:
  - ``--hf-repo`` / ``HF_WORK_REPO``: a gated or private HF dataset repo whose ``data/`` folder is a copy of the Drive
    folder (made by ``notebooks/drive_to_hf.ipynb``); needs ``HF_TOKEN``.
  - ``--url`` / ``DRIVE_FOLDER_URL``: the Drive folder link itself (private to the team, never commit it); the
    folder must be shared as "anyone with the link" (gdown cannot log in).

Result:
  data/PAB2025/annotation/test/ucc.json, data/PAB2025/ucc/<Class>/...   (PAB2025 ucc, research-only)
  runs/cands/cands_ucc_n1500_k50.json          M2 top-50 for ucc queries 0-1,499 (same file as the Colab runs)
  runs/cands/img_ucc_m2.npz                    M2 gallery features for ucc (skips re-encoding)
  runs/cands/rerank_ucc_base_l4_ms384.jsonl    zero-shot reranker scores (Colab L4, 384 px, K50), optional reuse
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
from pathlib import Path

COPIES = (
    ("cands_ucc_n1500_k50.json", "runs/cands/cands_ucc_n1500_k50.json"),
    ("img_ucc_m2.npz", "runs/cands/img_ucc_m2.npz"),
    ("rerank_ucc_full_ms384.jsonl", "runs/cands/rerank_ucc_base_l4_ms384.jsonl"),
)


def main() -> None:
    p = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hf-repo", default = os.environ.get("HF_WORK_REPO"), help = "gated/private HF dataset repo (data/)")
    p.add_argument("--url", default = os.environ.get("DRIVE_FOLDER_URL"))
    p.add_argument("--work", default = "data/drive_work", help = "where the Drive folder is downloaded")
    args = p.parse_args()
    if not args.hf_repo and not args.url:
        raise SystemExit("set HF_WORK_REPO (HF copy, e.g. hieuclc/public) or DRIVE_FOLDER_URL (Drive folder link)")
    work = Path(args.work)
    if args.hf_repo:
        from huggingface_hub import snapshot_download

        snapshot_download(args.hf_repo, repo_type = "dataset", local_dir = str(work.parent / "hf_work"),
                          allow_patterns = ["data/*"], token = os.environ.get("HF_TOKEN"))
        work = work.parent / "hf_work" / "data"
    elif not (work / "PAB2025" / "ucc.zip").exists():
        import gdown

        gdown.download_folder(args.url, output = str(work), quiet = False)

    pab = Path("data/PAB2025")
    (pab / "annotation/test").mkdir(parents = True, exist_ok = True)
    shutil.copy(work / "PAB2025/ucc.json", pab / "annotation/test/ucc.json")
    if not (pab / "ucc").is_dir():
        tmp = Path("data/ucc_tmp")
        subprocess.run(["unzip", "-q", "-o", str(work / "PAB2025/ucc.zip"), "-d", str(tmp)], check = True)
        # the zip also holds pose/ and hidden copies: keep the shortest folder that contains Abuse/
        abuse = sorted(glob.glob(f"{tmp}/**/Abuse", recursive = True), key = len)[0]
        shutil.move(os.path.dirname(abuse), pab / "ucc")
        shutil.rmtree(tmp)

    Path("runs/cands").mkdir(parents = True, exist_ok = True)
    for src, dst in COPIES:
        if (work / src).exists() and not Path(dst).exists():
            shutil.copy(work / src, dst)
            print(f"{src} -> {dst}")
    print("done: data/PAB2025 and runs/cands are ready; run `bash scripts/h100_reranker.sh check`")


if __name__ == "__main__":
    main()
