"""Download the arXiv source of every paper in papers.tsv into sources/<id>_<slug>/ (not in git: copyright stays with the authors).

    python thinking/lit-review/fetch_sources.py            # skips papers that are already there

Archives are unpacked with the "data" filter (no absolute paths, links outside the folder or devices). Nothing is executed.
"""

import csv
import gzip
import io
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_BYTES = 300 * 1024 * 1024


def fetch(arxiv_id: str) -> bytes:
    req = urllib.request.Request(f"https://arxiv.org/src/{arxiv_id}", headers={"User-Agent": "lit-review-script/1.0"})
    with urllib.request.urlopen(req, timeout=90) as r:
        data = r.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("archive too large")
    return data


def unpack(data: bytes, dst: Path) -> str:
    dst.mkdir(parents=True)
    if data[:4] == b"%PDF":
        (dst / "paper.pdf").write_bytes(data)
        return "pdf only"
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            t.extractall(dst, filter="data")
        return "tar"
    except tarfile.ReadError:  # a single gzipped .tex file
        (dst / "main.tex").write_bytes(gzip.decompress(data))
        return "single tex"


def main() -> int:
    failed = []
    for row in csv.DictReader((HERE / "papers.tsv").open(), delimiter="\t"):
        dst = HERE / "sources" / f"{row['id']}_{row['slug']}"
        if dst.exists() and any(dst.iterdir()):
            continue
        try:
            data = fetch(row["id"])
            kind = unpack(data, dst)
            print(f"{row['id']} {row['slug']}: {kind}, {len(data) / 1e6:.1f} MB, {len(list(dst.rglob('*.tex')))} tex", flush=True)
        except Exception as e:  # keep going, report at the end
            failed.append(row["id"])
            print(f"{row['id']} FAILED: {e}", flush=True)
        time.sleep(3)  # arXiv asks for one request every three seconds
    print("failed:", failed or "none")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
