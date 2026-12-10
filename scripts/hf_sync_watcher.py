"""Watch data/tars and push complete, settled shards to the gated HF dataset repo.

Drive sync may write files in place and non-atomically, so a shard is uploaded only when:
  1. its name is exactly <split>-NNNNN.tar (temp/partial names are ignored),
  2. its size and mtime have not changed for --settle seconds,
  3. it parses as a complete tar archive (truncated files fail this).
Runs every --interval seconds; exits once all expected train shards are on the Hub.

Usage:
  nohup caffeinate -i python scripts/hf_sync_watcher.py > runs/hf_sync/watcher.log 2>&1 &
"""

import argparse
import os
import re
import tarfile
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
SHARD_RE = re.compile(r"^(train|val)-\d{5}\.tar$")


def load_env(path: Path) -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def tar_ok(p: Path) -> bool:
    try:
        with tarfile.open(p, "r:") as tf:
            n = 0
            for m in tf:  # walks every header; a truncated file raises here
                n += 1
            return n > 0 and tf.offset <= p.stat().st_size
    except (tarfile.TarError, OSError, EOFError):
        return False


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="tungnguyenlam/CVaicity")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--expected-train", type=int, default=70)
    ap.add_argument("--interval", type=int, default=1800)
    ap.add_argument("--settle", type=int, default=600)
    ap.add_argument("--max-hours", type=float, default=72)
    args = ap.parse_args()

    load_env(ROOT / ".env")
    api = HfApi()
    data = Path(args.data)
    seen: dict[str, tuple[int, float, float]] = {}  # rel -> (size, mtime, first_seen_stable)
    deadline = time.time() + args.max_hours * 3600

    while time.time() < deadline:
        try:
            done = _cycle(api, args, data, seen)
        except Exception as exc:  # noqa: BLE001 - transient Hub/network errors: retry next cycle
            log(f"cycle failed, retrying in 120s: {exc!r}"[:500])
            time.sleep(120)
            continue
        if done:
            return

    log("max-hours reached - exiting")


def _cycle(api: HfApi, args: argparse.Namespace, data: Path, seen: dict) -> bool:
    info = api.dataset_info(args.repo, files_metadata=True)
    remote = {s.rfilename: s.size for s in info.siblings}

    ready, waiting = [], 0
    for p in sorted((data / "tars").glob("*/*.tar")):
        if not SHARD_RE.match(p.name):
            continue
        rel = p.relative_to(data).as_posix()
        st = p.stat()
        if remote.get(rel) == st.st_size:
            continue  # already on the Hub at this size
        key = (st.st_size, st.st_mtime)
        prev = seen.get(rel)
        if prev is None or prev[:2] != key:
            seen[rel] = (*key, time.time())
            waiting += 1
            continue
        if time.time() - prev[2] < args.settle:
            waiting += 1
            continue
        if not tar_ok(p):
            log(f"incomplete/corrupt tar, will retry: {rel}")
            seen.pop(rel, None)
            waiting += 1
            continue
        ready.append(rel)

    if ready:
        extras = [f"tars/{s}/{s}_pack_summary.json" for s in ("train", "val")] + ["curated/**", "README.md"]
        log(f"uploading {len(ready)} shard(s): {ready[0]} .. {ready[-1]}")
        api.upload_large_folder(
            repo_id=args.repo, repo_type="dataset", folder_path=str(data),
            allow_patterns=ready + extras, num_workers=4,
        )
        remote = {s.rfilename: s.size for s in api.dataset_info(args.repo).siblings}

    n_train = sum(1 for k in remote if re.match(r"^tars/train/train-\d{5}\.tar$", k))
    log(f"hub train shards {n_train}/{args.expected_train}; local waiting to settle {waiting}")
    if n_train >= args.expected_train and waiting == 0:
        log("ALL TRAIN SHARDS UPLOADED - exiting")
        return True
    time.sleep(args.interval if not ready else 60)
    return False


if __name__ == "__main__":
    main()
