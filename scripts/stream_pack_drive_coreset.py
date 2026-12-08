#!/usr/bin/env python3
"""Resumable streaming WebDataset `.tar` packer directly from Google Drive shard zips.

Downloads one `imgs_<shard>.zip` at a time into a temporary directory, packs only the
selected rows from the curated manifest into an atomic WebDataset `.tar` shard
(`{prefix}-{shard:05d}.tar`), and immediately deletes the temporary `.zip` (unless
`--keep-zips` is set or the zip came from `--existing-zip-dir`).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.coreset import parse_shard_id  # noqa: E402
from src.data.pack_tar import (  # noqa: E402
    _build_zip_index,
    _load_manifest,
    _make_sample_key,
    _resolve_zip_entry,
    _serializable_metadata,
)


def _write_bytes(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def _download_zip_with_retry(file_id: str, dst: Path, retries: int = 3) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(".zip.part")
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            if part.exists():
                part.unlink()
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                ct = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ct:
                    raise RuntimeError(f"Drive returned HTML instead of zip (Content-Type={ct})")
                expected_len = int(resp.headers.get("Content-Length") or 0)
                written = 0
                with part.open("wb") as out_f:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        written += len(chunk)
            if written < 1_000_000 or (expected_len > 0 and written != expected_len):
                raise RuntimeError(f"Incomplete download: got {written}, expected {expected_len}")
            with zipfile.ZipFile(part, "r") as zf:
                if len(zf.infolist()) == 0:
                    raise RuntimeError(f"Empty zip archive: {part}")
            part.rename(dst)
            return dst
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if part.exists():
                part.unlink()
            if attempt < retries:
                sleep_s = 5 * attempt
                print(
                    f"  [retry {attempt}/{retries}] download failed ({exc}); sleeping {sleep_s}s...",
                    flush=True,
                )
                time.sleep(sleep_s)
    raise RuntimeError(f"Failed downloading Drive id={file_id} to {dst}: {last_err}")


def pack_shard_from_zip(
    shard_id: int,
    shard_rows: list[dict[str, Any]],
    zip_path: Path,
    out_tar_path: Path,
) -> dict[str, Any]:
    out_tar_path.parent.mkdir(parents=True, exist_ok=True)
    part_tar = out_tar_path.with_suffix(".tar.part")
    if part_tar.exists():
        part_tar.unlink()

    packed = 0
    missing = 0
    missing_examples: list[str] = []
    payload_bytes = 0
    seen_keys: set[str] = set()

    with zipfile.ZipFile(zip_path, "r") as zf, tarfile.open(part_tar, "w") as tf:
        by_name, by_stem, by_slot = _build_zip_index(zf)
        for row in shard_rows:
            entry = _resolve_zip_entry(row, by_name, by_stem, by_slot)
            if entry is None:
                missing += 1
                if len(missing_examples) < 10:
                    missing_examples.append(str(row.get("image")))
                continue
            img_bytes = zf.read(entry)
            meta_bytes = _serializable_metadata(row)
            ext = entry.filename.rsplit(".", 1)[-1].lower() if "." in entry.filename else "jpg"
            key = _make_sample_key(row, shard_id, packed, seen_keys)
            _write_bytes(tf, f"{key}.{ext}", img_bytes)
            _write_bytes(tf, f"{key}.json", meta_bytes)
            packed += 1
            payload_bytes += len(img_bytes) + len(meta_bytes)

    part_tar.rename(out_tar_path)
    return {
        "shard_id": shard_id,
        "tar_path": str(out_tar_path),
        "expected": len(shard_rows),
        "packed": packed,
        "missing": missing,
        "missing_examples": missing_examples,
        "tar_bytes": out_tar_path.stat().st_size,
        "payload_bytes": payload_bytes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--drive-manifest", type=Path, default=Path("data/drive_manifest_full.json"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=str, required=True)
    parser.add_argument("--existing-zip-dir", type=Path, default=Path("data/audit"))
    parser.add_argument("--tmp-zip-dir", type=Path, default=Path("data/tmp_zips"))
    parser.add_argument("--shards", type=int, nargs="*", default=None, help="Optional subset of shard IDs.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent shard download+pack workers.")
    parser.add_argument("--keep-zips", action="store_true")
    parser.add_argument("--summary-out", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    drive_info = json.loads(args.drive_manifest.read_text(encoding="utf-8"))
    zips_meta: dict[str, dict[str, str]] = drive_info["zips"]

    rows = _load_manifest(args.manifest)
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[parse_shard_id(row)].append(row)

    target_shards = sorted(grouped.keys())
    if args.shards is not None:
        wanted = set(args.shards)
        target_shards = [s for s in target_shards if s in wanted]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.summary_out or (args.out_dir / f"{args.prefix}_pack_summary.json")
    shard_results: dict[str, dict[str, Any]] = {}
    if summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            shard_results = prev.get("shards", {})
        except Exception:
            shard_results = {}

    t_start = time.time()
    total_shards = len(target_shards)
    print(
        f"[stream_pack] prefix={args.prefix} | shards={total_shards} | workers={args.workers} | "
        f"total_rows={sum(len(grouped[s]) for s in target_shards)}",
        flush=True,
    )

    pending_shards: list[int] = []
    skipped = 0
    for sid in target_shards:
        out_tar = args.out_dir / f"{args.prefix}-{sid:05d}.tar"
        expected_rows = grouped[sid]
        if out_tar.exists() and str(sid) in shard_results and shard_results[str(sid)].get("packed") == len(expected_rows):
            skipped += 1
        else:
            pending_shards.append(sid)
    if skipped:
        print(f"[stream_pack] Skipping {skipped} already-packed shards; {len(pending_shards)} remaining.", flush=True)

    lock = threading.Lock()
    done_counter = skipped

    def _process_one(sid: int) -> dict[str, Any]:
        out_tar = args.out_dir / f"{args.prefix}-{sid:05d}.tar"
        expected_rows = grouped[sid]
        existing_zip = args.existing_zip_dir / f"imgs_{sid}.zip"
        downloaded_tmp = False
        t0 = time.time()
        if existing_zip.exists() and existing_zip.stat().st_size > 1_000_000:
            zip_path = existing_zip
            dl_s = 0.0
        else:
            zip_path = args.tmp_zip_dir / f"imgs_{sid}.zip"
            if not zip_path.exists() or zip_path.stat().st_size < 1_000_000:
                fid = zips_meta[str(sid)]["id"]
                _download_zip_with_retry(fid, zip_path)
            downloaded_tmp = True
            dl_s = time.time() - t0

        t1 = time.time()
        res = pack_shard_from_zip(sid, expected_rows, zip_path, out_tar)
        pack_s = time.time() - t1

        if downloaded_tmp and not args.keep_zips and zip_path.exists():
            zip_path.unlink()

        res["dl_sec"] = round(dl_s, 2)
        res["pack_sec"] = round(pack_s, 2)
        return res

    def _record_result(res: dict[str, Any]) -> None:
        nonlocal done_counter
        sid = int(res["shard_id"])
        with lock:
            done_counter += 1
            shard_results[str(sid)] = res
            tot_packed = sum(v["packed"] for v in shard_results.values())
            tot_missing = sum(v["missing"] for v in shard_results.values())
            tot_gb = sum(v["tar_bytes"] for v in shard_results.values()) / 1e9
            tmp_summary = summary_path.with_suffix(".json.tmp")
            tmp_summary.write_text(
                json.dumps(
                    {
                        "prefix": args.prefix,
                        "manifest": str(args.manifest),
                        "completed_shards": len(shard_results),
                        "total_packed": tot_packed,
                        "total_missing": tot_missing,
                        "total_tar_gb": round(tot_gb, 3),
                        "shards": shard_results,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp_summary.rename(summary_path)
            print(
                f"[{done_counter}/{total_shards}] shard {sid:02d}: packed={res['packed']}/{res['expected']} "
                f"missing={res['missing']} tar={res['tar_bytes']/1e6:.1f}MB dl={res['dl_sec']:.1f}s pack={res['pack_sec']:.1f}s "
                f"(cum={tot_packed} samples, {tot_gb:.2f}GB, elapsed={(time.time()-t_start)/60:.1f}m)",
                flush=True,
            )

    workers = max(1, int(args.workers))
    if workers == 1:
        for sid in pending_shards:
            _record_result(_process_one(sid))
    else:
        errors: list[tuple[int, Exception]] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(_process_one, sid): sid for sid in pending_shards}
            for fut in as_completed(fut_map):
                sid = fut_map[fut]
                try:
                    _record_result(fut.result())
                except Exception as exc:  # noqa: BLE001
                    errors.append((sid, exc))
                    print(f"[ERROR] shard {sid:02d} failed: {exc}", flush=True)
        if errors:
            raise RuntimeError(f"{len(errors)} shard(s) failed: {errors[:5]}")

    print(f"[stream_pack] DONE prefix={args.prefix} -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
