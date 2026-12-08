"""Stream shard zip archives directly into WebDataset `.tar` shards without disk extraction."""

from __future__ import annotations

import argparse
import io
import json
import re
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.data.coreset import parse_shard_id, parse_slot_key

_KEY_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _build_zip_index(zf: zipfile.ZipFile) -> tuple[dict[str, zipfile.ZipInfo], dict[str, zipfile.ZipInfo], dict[tuple[str, int], zipfile.ZipInfo]]:
    """Index zip entries by exact name, extensionless stem, and `(subdir, idx)` slot key."""
    by_name: dict[str, zipfile.ZipInfo] = {}
    by_stem: dict[str, zipfile.ZipInfo] = {}
    by_slot: dict[tuple[str, int], zipfile.ZipInfo] = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        by_name[info.filename] = info
        by_stem[info.filename.rsplit(".", 1)[0]] = info
        try:
            slot = parse_slot_key(info.filename)
            by_slot[slot] = info
        except ValueError:
            continue
    return by_name, by_stem, by_slot


def _resolve_zip_entry(
    row: dict[str, Any],
    by_name: dict[str, zipfile.ZipInfo],
    by_stem: dict[str, zipfile.ZipInfo],
    by_slot: dict[tuple[str, int], zipfile.ZipInfo],
) -> zipfile.ZipInfo | None:
    """Resolve JSONL `image` path (e.g. `train/imgs_0/goal/0.jpg`) to its zip entry."""
    raw_img = str(row["image"]).lstrip("/")
    candidates = [raw_img]
    if raw_img.startswith("train/"):
        candidates.append(raw_img[len("train/") :])

    for cand in candidates:
        if cand in by_name:
            return by_name[cand]
        stem = cand.rsplit(".", 1)[0]
        if stem in by_stem:
            return by_stem[stem]

    try:
        slot = tuple(row["slot_key"]) if "slot_key" in row else parse_slot_key(raw_img)
        if len(slot) == 2:
            key = (str(slot[0]), int(slot[1]))
            if key in by_slot:
                return by_slot[key]
    except (TypeError, ValueError):
        pass
    return None


def _make_sample_key(row: dict[str, Any], shard_id: int, seq_idx: int, seen_keys: set[str]) -> str:
    """Create a collision-free WebDataset sample key."""
    base_raw = str(row.get("image_id") or f"{shard_id}_{seq_idx}")
    key = _KEY_SANITIZE_RE.sub("_", base_raw).strip("_") or f"{shard_id}_{seq_idx}"
    if key in seen_keys:
        key = f"{key}_{seq_idx}"
    seen_keys.add(key)
    return key


def _serializable_metadata(row: dict[str, Any]) -> bytes:
    """Serialize row metadata to UTF-8 JSON bytes for `{key}.json`."""
    clean = dict(row)
    if isinstance(clean.get("slot_key"), tuple):
        clean["slot_key"] = list(clean["slot_key"])
    return json.dumps(clean, ensure_ascii=False).encode("utf-8")


def pack_manifest_to_tars(
    manifest_rows: list[dict[str, Any]],
    zip_dir: Path,
    out_dir: Path,
    prefix: str = "train",
    max_samples_per_tar: int = 10_000,
) -> dict[str, Any]:
    """Pack selected manifest rows directly from `imgs_<shard>.zip` into WebDataset `.tar` shards.

    Each `imgs_<shard>.zip` is opened at most once and read in memory without
    extracting its contents to disk. Writes `{key}.{ext}` and `{key}.json` pairs.
    """
    if max_samples_per_tar <= 0:
        raise ValueError(f"max_samples_per_tar must be positive, got {max_samples_per_tar}")

    out_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in manifest_rows:
        grouped[parse_shard_id(row)].append(row)

    packed_count = 0
    missing_count = 0
    missing_samples: list[str] = []
    total_payload_bytes = 0
    total_tar_bytes = 0
    tar_paths: list[str] = []
    seen_keys: set[str] = set()

    tar_idx = 0
    in_current_tar = 0
    current_tar: tarfile.TarFile | None = None
    current_tar_path: Path | None = None

    def _open_next_tar() -> None:
        nonlocal tar_idx, in_current_tar, current_tar, current_tar_path
        if current_tar is not None:
            current_tar.close()
        current_tar_path = out_dir / f"{prefix}-{tar_idx:05d}.tar"
        current_tar = tarfile.open(current_tar_path, "w")
        tar_paths.append(str(current_tar_path))
        tar_idx += 1
        in_current_tar = 0

    def _write_bytes(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
        info = tarfile.TarInfo(name=arcname)
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    try:
        for shard_id in sorted(grouped):
            shard_rows = grouped[shard_id]
            zip_path = zip_dir / f"imgs_{shard_id}.zip"
            if not zip_path.exists():
                missing_count += len(shard_rows)
                for r in shard_rows:
                    if len(missing_samples) < 20:
                        missing_samples.append(str(r.get("image", zip_path)))
                continue

            with zipfile.ZipFile(zip_path, "r") as zf:
                by_name, by_stem, by_slot = _build_zip_index(zf)
                for row in shard_rows:
                    entry = _resolve_zip_entry(row, by_name, by_stem, by_slot)
                    if entry is None:
                        missing_count += 1
                        if len(missing_samples) < 20:
                            missing_samples.append(str(row.get("image")))
                        continue

                    img_bytes = zf.read(entry)
                    meta_bytes = _serializable_metadata(row)
                    ext = entry.filename.rsplit(".", 1)[-1].lower() if "." in entry.filename else "jpg"
                    key = _make_sample_key(row, shard_id, packed_count, seen_keys)

                    if current_tar is None or in_current_tar >= max_samples_per_tar:
                        _open_next_tar()
                    assert current_tar is not None

                    _write_bytes(current_tar, f"{key}.{ext}", img_bytes)
                    _write_bytes(current_tar, f"{key}.json", meta_bytes)
                    packed_count += 1
                    in_current_tar += 1
                    total_payload_bytes += len(img_bytes) + len(meta_bytes)
    finally:
        if current_tar is not None:
            current_tar.close()

    for tp in tar_paths:
        p = Path(tp)
        if p.exists():
            total_tar_bytes += p.stat().st_size

    return {
        "prefix": prefix,
        "packed_count": packed_count,
        "missing_count": missing_count,
        "missing_samples": missing_samples,
        "total_bytes": total_tar_bytes,
        "total_payload_bytes": total_payload_bytes,
        "num_tars": len(tar_paths),
        "tar_paths": tar_paths,
    }


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "gallery" in data:
        return list(data["gallery"])
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported manifest structure in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack curated JSONL/JSON manifest directly from shard zips into WebDataset .tar shards."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Input JSONL or val JSON manifest.")
    parser.add_argument("--zip-dir", type=Path, required=True, help="Directory with imgs_<id>.zip files.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for .tar shards.")
    parser.add_argument("--prefix", type=str, default="train", help="Output shard filename prefix.")
    parser.add_argument("--max-samples-per-tar", type=int, default=10_000, help="Max samples per .tar file.")
    args = parser.parse_args()

    rows = _load_manifest(args.manifest)
    summary = pack_manifest_to_tars(
        rows,
        zip_dir=args.zip_dir,
        out_dir=args.out_dir,
        prefix=args.prefix,
        max_samples_per_tar=args.max_samples_per_tar,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
