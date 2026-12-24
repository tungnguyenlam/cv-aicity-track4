"""Score Stage-1 top-K candidates with ``Qwen3-VL-Reranker-2B`` into a resumable JSONL cache (Phase 3, M3).

Scores every query's top ``--top-k`` (100% routing) so routing budgets, blend weights and K are swept offline
for free (``scripts/eval_rerank.py``). Re-running skips pairs already in the cache; a larger ``--top-k`` only
scores the new pairs.

    python scripts/rerank_stage2.py --cands runs/eval_stage1/m2/cands_ucc.json --images dir:data/PAB2025 \\
        --cache runs/rerank/ucc_ms384.jsonl --top-k 10
    # images: dir:<root> (gallery_id is a relative path or stem), zip:<gallery.zip>, tar:<dir of val tars>
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.rerank.qwen_reranker import (  # noqa: E402
    DEFAULT_RERANKER_MODEL_ID,
    QwenVLReranker,
    RerankScoreCache,
    _strip_ext_key,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class ImageSource:
    """Picklable gallery-id -> PIL loader (opens zip/tar handles lazily per worker)."""

    def __init__(self, spec: str) -> None:
        kind, _, path = spec.partition(":")
        if kind not in ("dir", "zip", "tar") or not path:
            raise ValueError(f"--images must be dir:/zip:/tar:<path>, got {spec!r}")
        self.kind, self.path = kind, Path(path)
        self.index: dict[str, Any] = {}
        if kind == "dir":
            for p in self.path.rglob("*"):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                    rel = p.relative_to(self.path).as_posix()
                    self.index.setdefault(rel, str(p))
                    self.index.setdefault(p.stem, str(p))
        elif kind == "zip":
            import zipfile

            for m in zipfile.ZipFile(self.path).namelist():
                if m.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    self.index.setdefault(m, m)
                    self.index.setdefault(_strip_ext_key(m.rsplit("/", 1)[-1]), m)
        else:
            from scripts.eval_stage1 import index_tars

            self.index = index_tars(self.path)
        self._fh: Any = None

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_fh": None}

    def __call__(self, gid: str) -> Image.Image:
        key = gid if gid in self.index else _strip_ext_key(gid.rsplit("/", 1)[-1])
        ref = self.index[key]
        if self.kind == "dir":
            with Image.open(ref) as im:
                return im.convert("RGB")
        if self.kind == "zip":
            if self._fh is None:
                import zipfile

                self._fh = zipfile.ZipFile(self.path)
            data = self._fh.read(ref)
        else:
            tar_path, offset, size = ref
            if self._fh is None or self._fh.name != tar_path:
                if self._fh is not None:
                    self._fh.close()
                self._fh = open(tar_path, "rb")
            self._fh.seek(offset)
            data = self._fh.read(size)
        with Image.open(io.BytesIO(data)) as im:
            return im.convert("RGB")


class PairBatches(Dataset):
    """Each item is one ready-to-forward batch, built in a worker."""

    def __init__(self, pairs: list[tuple[str, str, str]], bs: int, source: ImageSource, rr: QwenVLReranker) -> None:
        self.batches = [pairs[i : i + bs] for i in range(0, len(pairs), bs)]
        self.source, self.rr = source, rr

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, i: int):
        b = self.batches[i]
        inputs = self.rr.prepare_inputs([c for _, _, c in b], [self.source(g) for _, g, _ in b])
        return b, inputs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cands", required=True, help="cands_<ds>.json from eval_stage1.py / predict_pab2026.py")
    p.add_argument("--images", required=True, help="dir:<root> | zip:<gallery.zip> | tar:<tar dir>")
    p.add_argument("--cache", required=True, help="JSONL score cache (resumable).")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--caption", choices=("raw", "lower"), default="raw",
                   help="Caption casing fed to the reranker (Stage 1 uses lower).")
    p.add_argument("--model", default=DEFAULT_RERANKER_MODEL_ID)
    p.add_argument("--max-side", type=int, default=384)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit-queries", type=int, default=0, help="Score only the first N queries (smoke).")
    p.add_argument("--hub-repo", default=None, help="Mirror the cache to this HF model repo every --hub-every s.")
    p.add_argument("--hub-every", type=int, default=600)
    args = p.parse_args()

    obj = json.loads(Path(args.cands).read_text())
    recs = obj["records"]
    if args.limit_queries:
        recs = recs[: args.limit_queries]
    cache = RerankScoreCache(args.cache)
    pairs: list[tuple[str, str, str]] = []
    total = 0
    for r in recs:
        cap = r.get("caption_raw", r["caption"]) if args.caption == "raw" else r["caption"]
        for c in r["candidates"][: args.top_k]:
            total += 1
            if not cache.has(r["query_id"], c["gallery_id"]):
                pairs.append((str(r["query_id"]), str(c["gallery_id"]), cap))
    log(f"{len(recs)} queries, {total} pairs at K={args.top_k}; cached {total - len(pairs)}, to score {len(pairs)}")
    if not pairs:
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    rr = QwenVLReranker(model_id=args.model, dtype=("bfloat16" if torch.cuda.is_bf16_supported(including_emulation=False) else "float16")
                        if dev.type == "cuda" else "auto", device=dev,
                        max_side=args.max_side)
    source = ImageSource(args.images)
    rr_cpu = QwenVLReranker(model_id=args.model, device="cpu", max_side=args.max_side)  # processor-only copy
    rr_cpu.prepare_inputs(["x"], [Image.new("RGB", (64, 64))])  # load processor before forking
    dl = DataLoader(PairBatches(pairs, args.bs, source, rr_cpu), batch_size=None, shuffle=False,
                    num_workers=args.workers, prefetch_factor=4 if args.workers else None)
    rr.load()
    log(f"loaded {args.model} on {dev} ({rr.dtype}), max_side={args.max_side}, bs={args.bs}")

    t0 = last_push = time.time()
    done = 0
    for bi, (batch, inputs) in enumerate(dl):
        scores = rr.score_inputs(inputs)
        cache.put_many([{"query_id": q, "gallery_id": g, **s} for (q, g, _), s in zip(batch, scores)])
        done += len(batch)
        if bi % 20 == 0 or done == len(pairs):
            el = time.time() - t0
            peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
            log(f"{done}/{len(pairs)} pairs  {done / el:.1f} pairs/s  eta {(len(pairs) - done) / max(done / el, 1e-6) / 60:.1f} min"
                f"  vram_peak_gb {peak:.1f}")
        if args.hub_repo and time.time() - last_push > args.hub_every:
            _push(args.hub_repo, Path(args.cache))
            last_push = time.time()
    if args.hub_repo:
        _push(args.hub_repo, Path(args.cache))
    el = time.time() - t0
    log(f"done: {done} pairs in {el / 60:.1f} min ({1000 * el / max(done, 1):.1f} ms/pair)")


def _push(repo: str, path: Path) -> None:
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo, private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(path), path_in_repo=f"rerank/{path.name}", repo_id=repo)
        log(f"mirrored {path.name} -> {repo}")
    except Exception as exc:  # noqa: BLE001 — mirroring must never kill the scoring run
        log(f"hub mirror failed: {exc}")


if __name__ == "__main__":
    main()
