"""Option B: merge dataset-provided (PAB2025 ``hard_i_id``) twins with mined twins into one index.

For every core-set anchor, ``cf_image_ids`` lists the given twin first (when the partner is itself in the
core-set and carries a different ``action_norm``), followed by the mined twins from
``scripts/mine_counterfactuals.py``. ``cf_is_given`` flags the given entry so the trainer can prefer it
(``--cf-given-prob``). Given twins skip the mined-only caption guard on purpose: for a true twin, the
anchor caption preferring the twin is a hard example, not a label error. That rate is reported as
``frozen_confusion_on_given`` (frozen SigLIP2 baseline).

Only PAB2025 *train* annotations are read (never test / multi-weather).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def load_dotenv(path: Path) -> None:
    if path.is_file():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mined-dir", default="runs/mine_cf", help="dir with counterfactual_index.parquet, ids.json, *_embs_fp16.npy")
    p.add_argument("--coreset-manifest", default="data/curated/train_coreset_manifest.jsonl")
    p.add_argument("--pab2025-train-dir", default="data/PAB2025/annotation/train")
    p.add_argument("--out", default="runs/mine_cf/counterfactual_index_merged.parquet")
    p.add_argument("--hf-repo", default="tungnguyenlam/CVaicity")
    p.add_argument("--upload-prefix", default="", help="e.g. mined/siglip2-so400m-384 (empty = no upload)")
    args = p.parse_args()

    mined_dir = Path(args.mined_dir)
    ids = [str(x) for x in json.loads((mined_dir / "ids.json").read_text())]
    row_of = {sid: i for i, sid in enumerate(ids)}
    core = {}
    with open(args.coreset_manifest, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            core[str(r["image_id"])] = str(r.get("action_norm", ""))
    assert set(core) == set(ids), "core-set manifest and mined ids.json disagree"

    hard: dict[str, str] = {}
    for f in sorted(Path(args.pab2025_train_dir).glob("attr_*.json")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if str(r["image_id"]) in core:
                    hard[str(r["image_id"])] = str(r["hard_i_id"])

    mined = {str(r["image_id"]): r for r in pq.read_table(mined_dir / "counterfactual_index.parquet").to_pylist()}
    img = np.load(mined_dir / "img_embs_fp16.npy", mmap_mode="r")
    txt = np.load(mined_dir / "txt_embs_fp16.npy", mmap_mode="r")

    out_ids, out_cf, out_given, out_cos = [], [], [], []
    n_given = n_given_same_action = n_mined_only = n_none = n_confused = n_partner_missing = 0
    given_cos = []
    for sid in ids:
        cf: list[str] = []
        flags: list[bool] = []
        coss: list[float] = []
        partner = hard.get(sid)
        if partner is None or partner not in core or partner == sid:
            n_partner_missing += 1
        elif core[partner] == core[sid]:
            n_given_same_action += 1
        else:
            a, b = row_of[sid], row_of[partner]
            va, vb, ta = (np.asarray(x, dtype=np.float32) for x in (img[a], img[b], txt[a]))
            c = float(va @ vb)
            cf.append(partner)
            flags.append(True)
            coss.append(c)
            given_cos.append(c)
            n_confused += int(float(ta @ vb) >= float(ta @ va))
            n_given += 1
        m = mined.get(sid)
        if m:
            for cid, c in zip(m["cf_image_ids"] or [], m["cf_cos"] or []):
                if cid not in cf:
                    cf.append(str(cid))
                    flags.append(False)
                    coss.append(float(c))
        if not flags or not flags[0]:
            if cf:
                n_mined_only += 1
            else:
                n_none += 1
        out_ids.append(sid)
        out_cf.append(cf)
        out_given.append(flags)
        out_cos.append(coss)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"image_id": out_ids, "cf_image_ids": out_cf, "cf_is_given": out_given, "cf_cos": out_cos}), out
    )
    n = len(ids)
    gc = np.array(given_cos) if given_cos else np.zeros(1)
    report = {
        "n_anchors": n,
        "given": n_given,
        "given_rate": n_given / n,
        "given_dropped_same_action": n_given_same_action,
        "partner_not_in_coreset": n_partner_missing,
        "mined_only": n_mined_only,
        "no_twin": n_none,
        "coverage_any": 1 - n_none / n,
        "given_img_cos_p10_p50_p90": [float(x) for x in np.percentile(gc, [10, 50, 90])],
        "frozen_confusion_on_given": n_confused / max(n_given, 1),
    }
    (out.parent / "merge_report.json").write_text(json.dumps(report, indent=2))
    print("MERGE " + json.dumps(report), flush=True)

    if args.upload_prefix:
        from huggingface_hub import HfApi

        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        api = HfApi()
        for local in (out, out.parent / "merge_report.json"):
            api.upload_file(
                path_or_fileobj=str(local), path_in_repo=f"{args.upload_prefix}/{local.name}",
                repo_id=args.hf_repo, repo_type="dataset",
                commit_message="Add merged (given + mined) counterfactual index",
            )
        print(f"uploaded to {args.hf_repo}/{args.upload_prefix}", flush=True)


if __name__ == "__main__":
    main()
