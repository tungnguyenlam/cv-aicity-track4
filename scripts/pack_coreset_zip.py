"""Repack WebDataset train shards into one flat zip for Colab.

Layout inside the zip:
  images/<image_id>.webp
  annotations.jsonl   (one JSON row per image, same fields as the tar .json; adds "file")

Images are stored uncompressed (webp is already compressed), so unzip is I/O bound.

Usage:
  python scripts/pack_coreset_zip.py --tars data/tars/train --out data/zips/train_coreset_200k.zip
"""

import argparse
import json
import tarfile
import zipfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tars", type=Path, default=Path("data/tars/train"))
    ap.add_argument("--out", type=Path, default=Path("data/zips/train_coreset_200k.zip"))
    args = ap.parse_args()

    shards = sorted(args.tars.glob("*-[0-9][0-9][0-9][0-9][0-9].tar"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    part = args.out.with_suffix(".zip.part")
    rows: list[dict] = []
    n_img = 0
    with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for i, shard in enumerate(shards):
            pending: dict[str, dict] = {}
            with tarfile.open(shard, "r:") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    key, ext = m.name.rsplit(".", 1)
                    data = tf.extractfile(m).read()
                    if ext == "json":
                        pending.setdefault(key, {})["meta"] = json.loads(data)
                    else:
                        arc = f"images/{key}.{ext}"
                        zf.writestr(arc, data)
                        pending.setdefault(key, {})["file"] = arc
                        n_img += 1
            for key, v in pending.items():
                if "meta" not in v or "file" not in v:
                    raise RuntimeError(f"{shard.name}: incomplete sample {key}")
                rows.append({**v["meta"], "file": v["file"]})
            print(f"[{i + 1}/{len(shards)}] {shard.name} -> {n_img} images", flush=True)
        zf.writestr("annotations.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    if len(rows) != n_img:
        raise RuntimeError(f"rows {len(rows)} != images {n_img}")
    part.rename(args.out)
    print(f"DONE {args.out} images={n_img} size={args.out.stat().st_size / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
