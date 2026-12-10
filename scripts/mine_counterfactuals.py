"""Phase 1 step 4: encode the 200k train core-set with frozen SigLIP2 and mine visual counterfactuals.

Outputs (in ``--out-dir``), consumed by ``src/models/train.py``:
  - ``img_embs_fp16.npy`` / ``txt_embs_fp16.npy``: L2-normalised frozen SigLIP2 embeddings [N, D]
    (``--frozen-img-embs`` / ``--frozen-txt-embs``; also the teacher for the KL loss).
  - ``ids.json``: row -> ``image_id`` (``--frozen-ids-json``).
  - ``counterfactual_index.parquet``: ``image_id``, ``cf_image_ids``, ``cf_cos``, ``cf_same_scene``
    (``--counterfactual-parquet``).
  - ``report.json``: coverage / similarity / same-scene stats.

A counterfactual of anchor ``a`` is an image ``c`` with
  cos(v_a, v_c) >= cos_min, action_norm(c) != action_norm(a), and two false-negative guards:
  cos(t_a, v_c) < cos(t_a, v_a) (a's own caption still prefers a) and cos(t_a, t_c) < max_text_cos.
Same-scene candidates are ranked first, then by image cosine.

Image preprocessing matches ``CCTVAugmentation(enabled=False)`` (bicubic 384, mean/std 0.5) and text
is lowercased + ``padding="max_length", max_length=64`` (SigLIP2 convention) so cached teachers match the trainer.
Image encoding is resumable (memmap + progress file).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.siglip2_wrapper import DEFAULT_SIGLIP2_MODEL_ID, resolve_torch_dtype  # noqa: E402
from src.models.train import CCTVAugmentation  # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


class ZipImageDataset(Dataset):
    """Reads ``images/<id>.webp`` members from the stored core-set zip; one ZipFile per worker."""

    def __init__(self, zip_path: Path, files: list[str], image_size: int) -> None:
        self.zip_path = zip_path
        self.files = files
        self.transform = CCTVAugmentation(image_size=image_size, enabled=False)
        self._zf: zipfile.ZipFile | None = None

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path)
        with self._zf.open(self.files[idx]) as fh:
            img = Image.open(fh)
            img.load()
        return self.transform(img)


def write_progress(path: Path, done: int) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"done": done}))
    os.replace(tmp, path)


def ensure_zip(args: argparse.Namespace) -> Path:
    zp = Path(args.zip)
    if zp.is_file():
        return zp
    from huggingface_hub import hf_hub_download

    log(f"downloading {args.hf_repo}:{args.hf_zip_path} -> {zp.parent}")
    t0 = time.time()
    got = hf_hub_download(
        repo_id=args.hf_repo, repo_type="dataset", filename=args.hf_zip_path, local_dir=str(zp.parent)
    )
    got_p = Path(got)
    if got_p.resolve() != zp.resolve():
        zp.parent.mkdir(parents=True, exist_ok=True)
        got_p.replace(zp)
    log(f"zip ready: {zp.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f}s")
    return zp


@torch.no_grad()
def encode_images(model, zip_path: Path, files: list[str], out_dir: Path, args, device) -> np.ndarray:
    n = len(files)
    dim = model.config.vision_config.hidden_size
    emb_path = out_dir / "img_embs_fp16.npy"
    prog_path = out_dir / "img_progress.json"
    done = 0
    if emb_path.is_file() and prog_path.is_file():
        done = int(json.loads(prog_path.read_text())["done"])
        embs = np.lib.format.open_memmap(emb_path, mode="r+")
        if embs.shape != (n, dim):
            raise RuntimeError(f"existing {emb_path} has shape {embs.shape}, expected {(n, dim)}")
        log(f"resuming image encoding at {done}/{n}")
    else:
        embs = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(n, dim))
    if done >= n:
        return np.asarray(embs)

    ds = ZipImageDataset(zip_path, files[done:], args.image_size)
    dl = DataLoader(
        ds, batch_size=args.img_bs, num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers > 0 else None,
    )
    dtype = resolve_torch_dtype(args.dtype)
    t0 = time.time()
    pos = done
    for bi, px in enumerate(dl):
        px = px.to(device, non_blocking=True, dtype=dtype)
        feats = model.get_image_features(pixel_values=px)
        feats = getattr(feats, "pooler_output", feats)
        feats = F.normalize(feats.float(), dim=-1)
        b = feats.shape[0]
        embs[pos : pos + b] = feats.cpu().numpy().astype(np.float16)
        pos += b
        if (bi + 1) % args.flush_every == 0 or pos >= n:
            embs.flush()
            write_progress(prog_path, pos)
            rate = (pos - done) / max(time.time() - t0, 1e-6)
            log(f"images {pos}/{n}  {rate:.0f} img/s  eta {(n - pos) / max(rate, 1e-6) / 60:.1f} min")
    embs.flush()
    write_progress(prog_path, pos)
    return np.asarray(embs)


@torch.no_grad()
def encode_texts(model, tokenizer, captions: list[str], out_dir: Path, args, device) -> np.ndarray:
    emb_path = out_dir / "txt_embs_fp16.npy"
    if emb_path.is_file() and not args.recompute_text:
        arr = np.load(emb_path)
        if arr.shape[0] == len(captions):
            log("text embeddings already present, skipping")
            return arr
    out = []
    t0 = time.time()
    for i in range(0, len(captions), args.txt_bs):
        tok = tokenizer(
            captions[i : i + args.txt_bs], padding="max_length", truncation=True, max_length=64,
            return_tensors="pt",
        ).to(device)
        feats = model.get_text_features(**tok)
        feats = getattr(feats, "pooler_output", feats)
        out.append(F.normalize(feats.float(), dim=-1).cpu().numpy().astype(np.float16))
    arr = np.concatenate(out, 0)
    np.save(emb_path, arr)
    log(f"texts {len(captions)} in {time.time() - t0:.0f}s")
    return arr


@torch.no_grad()
def mine(img: np.ndarray, txt: np.ndarray, rows: list[dict], args, device) -> tuple[dict, dict]:
    n = img.shape[0]
    V = torch.from_numpy(img).to(device)  # fp16 [N, D]
    T = torch.from_numpy(txt).to(device)
    action_codes = {a: i for i, a in enumerate(sorted({str(r.get("action_norm", "")) for r in rows}))}
    scene_codes = {s: i for i, s in enumerate(sorted({str(r.get("scene_norm", "")) for r in rows}))}
    act = torch.tensor([action_codes[str(r.get("action_norm", ""))] for r in rows], device=device)
    scn = torch.tensor([scene_codes[str(r.get("scene_norm", ""))] for r in rows], device=device)
    self_tv = (T.float() * V.float()).sum(-1)  # cos(t_a, v_a)

    k = min(args.search_k, n - 1)
    cf_idx = np.full((n, args.n_cf), -1, dtype=np.int64)
    cf_cos = np.zeros((n, args.n_cf), dtype=np.float32)
    cf_same = np.zeros((n, args.n_cf), dtype=bool)
    best_valid_cos = np.full(n, -1.0, dtype=np.float32)  # best cos ignoring cos_min, for coverage curve
    rejected = {"same_action": 0, "caption_prefers_cf": 0, "near_dup_caption": 0}
    t0 = time.time()
    for s in range(0, n, args.mine_bs):
        e = min(n, s + args.mine_bs)
        q = torch.arange(s, e, device=device)
        sims = V[s:e] @ V.T  # [B, N] fp16
        sims[torch.arange(e - s, device=device), q] = -2.0
        top_cos, top_idx = sims.float().topk(k, dim=1)
        diff_act = act[top_idx] != act[q][:, None]
        tv = torch.einsum("bd,bkd->bk", T[s:e].float(), V[top_idx].float())
        caption_ok = tv < self_tv[q][:, None]
        tt = torch.einsum("bd,bkd->bk", T[s:e].float(), T[top_idx].float())
        text_ok = tt < args.max_text_cos
        rejected["same_action"] += int((~diff_act).sum())
        rejected["caption_prefers_cf"] += int((diff_act & ~caption_ok).sum())
        rejected["near_dup_caption"] += int((diff_act & caption_ok & ~text_ok).sum())
        valid = diff_act & caption_ok & text_ok
        same = scn[top_idx] == scn[q][:, None]
        best = torch.where(valid, top_cos, torch.full_like(top_cos, -1.0)).max(1).values
        best_valid_cos[s:e] = best.cpu().numpy()
        keep = valid & (top_cos >= args.cos_min)
        # rank: same-scene first, then cosine (cosines are in [-1, 1], so +4 dominates)
        score = torch.where(keep, top_cos + 4.0 * same.float(), torch.full_like(top_cos, -10.0))
        order = score.argsort(dim=1, descending=True)[:, : args.n_cf]
        sel_keep = keep.gather(1, order).cpu().numpy()
        sel_idx = top_idx.gather(1, order).cpu().numpy()
        sel_cos = top_cos.gather(1, order).cpu().numpy()
        sel_same = same.gather(1, order).cpu().numpy()
        cf_idx[s:e] = np.where(sel_keep, sel_idx, -1)
        cf_cos[s:e] = np.where(sel_keep, sel_cos, 0.0)
        cf_same[s:e] = sel_keep & sel_same
        if (s // args.mine_bs) % 20 == 0:
            log(f"mined {e}/{n}")
    log(f"mining done in {time.time() - t0:.0f}s")

    n_found = (cf_idx >= 0).sum(1)
    valid_cos = cf_cos[cf_idx >= 0]
    is_anom = np.array([bool(r.get("is_anomaly")) for r in rows])
    stats = {
        "n_anchors": int(n),
        "cos_min": args.cos_min,
        "max_text_cos": args.max_text_cos,
        "search_k": k,
        "n_cf": args.n_cf,
        "coverage_ge1": float((n_found >= 1).mean()),
        "coverage_full": float((n_found >= args.n_cf).mean()),
        "coverage_ge1_anomaly": float((n_found[is_anom] >= 1).mean()) if is_anom.any() else None,
        "coverage_ge1_normal": float((n_found[~is_anom] >= 1).mean()) if (~is_anom).any() else None,
        "mean_cf_per_anchor": float(n_found.mean()),
        "cf_cos_mean": float(valid_cos.mean()) if valid_cos.size else None,
        "cf_cos_p10_p50_p90": [float(x) for x in np.percentile(valid_cos, [10, 50, 90])] if valid_cos.size else None,
        "same_scene_rate": float(cf_same[cf_idx >= 0].mean()) if valid_cos.size else None,
        "coverage_vs_cos_min": {
            f"{t:.2f}": float((best_valid_cos >= t).mean()) for t in (0.6, 0.65, 0.7, 0.75, 0.8, 0.85)
        },
        "rejected_in_topk": rejected,
        "n_actions": len(action_codes),
        "n_scenes": len(scene_codes),
    }
    return {"idx": cf_idx, "cos": cf_cos, "same": cf_same}, stats


def write_parquet(path: Path, ids: list[str], cf: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    cf_ids, cf_cos, cf_same = [], [], []
    for i in range(len(ids)):
        m = cf["idx"][i] >= 0
        cf_ids.append([ids[j] for j in cf["idx"][i][m]])
        cf_cos.append([float(x) for x in cf["cos"][i][m]])
        cf_same.append([bool(x) for x in cf["same"][i][m]])
    table = pa.table({"image_id": ids, "cf_image_ids": cf_ids, "cf_cos": cf_cos, "cf_same_scene": cf_same})
    pq.write_table(table, path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", default="data/zips/train_coreset_200k.zip")
    p.add_argument("--hf-repo", default="tungnguyenlam/CVaicity")
    p.add_argument("--hf-zip-path", default="zips/train_coreset_200k.zip")
    p.add_argument("--out-dir", default="runs/mine_cf")
    p.add_argument("--model-id", default=DEFAULT_SIGLIP2_MODEL_ID)
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--image-size", type=int, default=384)
    p.add_argument("--img-bs", type=int, default=256)
    p.add_argument("--txt-bs", type=int, default=1024)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    p.add_argument("--flush-every", type=int, default=50)
    p.add_argument("--mine-bs", type=int, default=2048)
    p.add_argument("--search-k", type=int, default=64)
    p.add_argument("--n-cf", type=int, default=3)
    p.add_argument("--cos-min", type=float, default=0.75)
    p.add_argument("--max-text-cos", type=float, default=0.95)
    p.add_argument("--recompute-text", action="store_true", help="re-encode captions even if cached")
    p.add_argument("--limit", type=int, default=0, help="smoke test: only the first N samples")
    p.add_argument("--upload-prefix", default="", help="e.g. mined/siglip2-so400m-384 (empty = no upload)")
    args = p.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        log(f"GPU {torch.cuda.get_device_name(0)}  bf16={torch.cuda.is_bf16_supported()}")
        if args.dtype in ("bf16", "bfloat16") and not torch.cuda.is_bf16_supported():
            args.dtype = "fp16"
            log("bf16 unsupported -> fp16")
    else:
        args.dtype = "fp32"

    zip_path = ensure_zip(args)
    with zipfile.ZipFile(zip_path) as zf:
        rows = [json.loads(line) for line in zf.read("annotations.jsonl").decode("utf-8").splitlines() if line]
    if args.limit:
        rows = rows[: args.limit]
    ids = [str(r["image_id"]) for r in rows]
    assert len(set(ids)) == len(ids), "duplicate image_id in annotations"
    files = [r["file"] for r in rows]
    captions = [str(r.get("caption", "")).lower() for r in rows]  # SigLIP2 trained on lowercased text
    log(f"{len(rows)} samples")

    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(args.model_id, torch_dtype=resolve_torch_dtype(args.dtype)).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    t_start = time.time()
    txt = encode_texts(model, tokenizer, captions, out_dir, args, device)
    img = encode_images(model, zip_path, files, out_dir, args, device)
    t_enc = time.time() - t_start
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    (out_dir / "ids.json").write_text(json.dumps(ids))

    cf, stats = mine(img, txt, rows, args, device)
    write_parquet(out_dir / "counterfactual_index.parquet", ids, cf)
    paired = float((torch.from_numpy(txt).float() * torch.from_numpy(img).float()).sum(-1).mean())
    report = {
        "model_id": args.model_id,
        "dtype": args.dtype,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "encode_seconds": round(t_enc, 1),
        "mean_paired_text_image_cos": paired,
        "embedding_dim": int(img.shape[1]),
        **stats,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    log("REPORT " + json.dumps(report))

    if args.upload_prefix:
        from huggingface_hub import HfApi

        api = HfApi()
        files_up = ["img_embs_fp16.npy", "txt_embs_fp16.npy", "ids.json", "counterfactual_index.parquet", "report.json"]
        for attempt in range(5):
            try:
                api.upload_folder(
                    repo_id=args.hf_repo, repo_type="dataset", folder_path=str(out_dir),
                    path_in_repo=args.upload_prefix, allow_patterns=files_up,
                    commit_message=f"Add frozen SigLIP2 embeddings + counterfactual index ({len(ids)} anchors)",
                )
                log(f"uploaded to {args.hf_repo}/{args.upload_prefix}")
                break
            except Exception as exc:  # noqa: BLE001
                log(f"upload retry {attempt}: {exc!r}"[:300])
                time.sleep(60)
        else:
            raise SystemExit("upload failed after 5 attempts")


if __name__ == "__main__":
    main()
