"""Stage-1 retrieval eval for B0 / B1 / M1 / M2 on labeled tiers (``val_syn_18x``, PAB2025 ``ucc``).

Text variants x long-query modes per dataset:
  - ``raw`` / ``lower`` captions (SigLIP2 was trained on lowercased text).
  - ``standard_64`` (B0: one 64-token pass) / ``sentence_window_score_mean_max`` (B1).

Models:
  - no ``--checkpoint``: frozen SigLIP2 (B0/B1 rows).
  - ``vanilla_dora`` checkpoint (M1): adapted backbone embedding.
  - ``wise_ortho_dora`` checkpoint (M2): score = (1-b)<t0,v0> + b(1-a_q)<t_app,v_app> + b*a_q<t_act,v_act>,
    with frozen anchors (t0, v0) from the adapter-disabled backbone, exactly the symmetric composition used in
    training. ``--betas`` sweeps b with no re-encoding.

Images use ``CCTVAugmentation(enabled=False)`` and text uses ``padding="max_length", max_length=64``, matching
the trainer and the cached teacher. Image features are cached per dataset/model in ``--out-dir``.

PAB2025 ``test`` / ``multi-weather`` are deliberately not offered: their images are byte-identical to the
PAB2026 gallery (see WORKLOG 2026-12-10), so they must not drive model selection.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.eval.metrics import compute_retrieval_metrics  # noqa: E402
from src.models.siglip2_wrapper import (  # noqa: E402
    DEFAULT_SIGLIP2_MODEL_ID,
    extract_pooler_output,
    load_siglip2_backbone,
    resolve_torch_dtype,
    unwrap_backbone,
)
from src.models.train import CCTVAugmentation  # noqa: E402
from src.models.wise_ortho_dora import WiSEOrthoDoRA  # noqa: E402
from src.retrieval.long_query import compute_long_query_sims  # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
LONG_MODES = ("standard_64", "sentence_window_score_mean_max")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- datasets


class ImageListDataset(Dataset):
    """Images from files ``("file", path)``, zip members ``("zip", zip_path, member)`` or tar members
    ``("tar", tar_path, offset, size)``."""

    def __init__(self, items: list[tuple], image_size: int) -> None:
        self.items = items
        self.transform = CCTVAugmentation(image_size=image_size, enabled=False)
        self._fhs: dict[str, Any] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> torch.Tensor:
        item = self.items[idx]
        if item[0] == "file":
            img = Image.open(item[1])
            img.load()
        elif item[0] == "zip":
            import zipfile

            zf = self._fhs.get(item[1])
            if zf is None:
                zf = self._fhs[item[1]] = zipfile.ZipFile(item[1])
            img = Image.open(io.BytesIO(zf.read(item[2])))
            img.load()
        else:
            _, tar_path, offset, size = item
            fh = self._fhs.get(tar_path)
            if fh is None:
                fh = self._fhs[tar_path] = open(tar_path, "rb")
            fh.seek(offset)
            img = Image.open(io.BytesIO(fh.read(size)))
            img.load()
        return self.transform(img)


def index_tars(tar_dir: Path) -> dict[str, tuple[str, int, int]]:
    """Map ``image_id`` -> (tar path, data offset, size) for every image member."""
    index: dict[str, tuple[str, int, int]] = {}
    for tp in sorted(tar_dir.glob("*.tar")):
        with tarfile.open(tp) as tf:
            for m in tf:
                if m.isfile() and m.name.rsplit(".", 1)[-1].lower() in ("webp", "jpg", "jpeg", "png"):
                    index[m.name.rsplit(".", 1)[0]] = (str(tp), m.offset_data, m.size)
    return index


def load_val_syn(manifest: Path, tar_dir: Path) -> dict[str, Any]:
    m = json.loads(manifest.read_text())
    index = index_tars(tar_dir)
    missing = [g["image_id"] for g in m["gallery"] if g["image_id"] not in index]
    if missing:
        raise FileNotFoundError(f"{len(missing)} gallery images missing from {tar_dir}, e.g. {missing[:3]}")
    items = [("tar", *index[g["image_id"]]) for g in m["gallery"]]
    qs = m["queries"]
    return {
        "captions": [q["caption"] for q in qs],
        "gt": [int(q["gt_gallery_idx"]) for q in qs],
        "items": items,
        "gallery_ids": [str(g["image_id"]) for g in m["gallery"]],
        "groups": {"anomaly": np.array([bool(q["is_anomaly"]) for q in qs])},
    }


def load_ucc(pab_root: Path) -> dict[str, Any]:
    rows = [json.loads(l) for l in (pab_root / "annotation/test/ucc.json").read_text().splitlines() if l.strip()]
    caps = [r["caption"][0] if isinstance(r["caption"], list) else r["caption"] for r in rows]
    items = [("file", str(pab_root / r["image"])) for r in rows]
    return {
        "captions": caps,
        "gt": list(range(len(rows))),
        "items": items,
        "gallery_ids": [str(r["image"]) for r in rows],
        "groups": {"anomaly": np.array([r["class"] != "Normal" for r in rows])},
    }


# ----------------------------------------------------------------------------- model


class Encoder:
    """Frozen SigLIP2 or a trained ``WiSEOrthoDoRA`` checkpoint, exposing per-component features."""

    def __init__(self, model_id: str, checkpoint: str | None, device: torch.device, dtype: torch.dtype) -> None:
        self.device, self.dtype = device, dtype
        backbone, self.tokenizer, _ = load_siglip2_backbone(model_id=model_id, dtype=dtype, device=device)
        self.mode = "frozen"
        self.model: WiSEOrthoDoRA | None = None
        if checkpoint:
            cfg = torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]
            self.model = WiSEOrthoDoRA(
                backbone=backbone,
                mode=cfg["mode"],
                head_hidden_dim=cfg.get("head_hidden_dim", 512),
                gate_hidden_dim=cfg.get("gate_hidden_dim", 128),
                beta=cfg.get("beta", 0.5),
                n_dora_layers=cfg["n_dora_layers"],
                dora_r=cfg["dora_r"],
                dora_alpha=cfg["dora_alpha"],
                dora_dropout=cfg.get("dora_dropout", 0.0),
                target_projs=cfg.get("target_projs", ("q_proj", "k_proj", "v_proj", "out_proj")),
            ).to(device)
            info = self.model.load_checkpoint(checkpoint)
            self.model.eval()
            self.mode = cfg["mode"]
            log(f"loaded {cfg['mode']} checkpoint step={info['global_step']} from {checkpoint}")
        self.backbone = backbone if self.model is None else self.model.backbone

    def _frozen_ctx(self):
        import contextlib

        if self.model is not None and hasattr(self.model.backbone, "disable_adapter"):
            return self.model.backbone.disable_adapter()
        return contextlib.nullcontext()

    @torch.no_grad()
    def images(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        pv = pixel_values.to(self.device, dtype=self.dtype, non_blocking=True)
        base = unwrap_backbone(self.backbone)
        if self.model is None:
            raw = extract_pooler_output(base.get_image_features(pixel_values=pv))
            return {"emb": F.normalize(raw.float(), dim=-1)}
        out = self.model.encode_images(pv)
        if self.mode == "vanilla_dora":
            return {"emb": out["emb"]}
        with self._frozen_ctx():
            v0 = extract_pooler_output(base.get_image_features(pixel_values=pv))
        return {"v0": F.normalize(v0.float(), dim=-1), "z_app": out["z_app"], "z_act": out["z_act"]}

    @torch.no_grad()
    def texts(self, texts: list[str], bs: int = 128) -> dict[str, np.ndarray]:
        parts: dict[str, list[torch.Tensor]] = {}
        base = unwrap_backbone(self.backbone)
        for i in range(0, len(texts), bs):
            tok = self.tokenizer(
                texts[i : i + bs], padding="max_length", truncation=True, max_length=64, return_tensors="pt"
            ).to(self.device)
            if self.model is None:
                out = {"emb": F.normalize(extract_pooler_output(base.get_text_features(**tok)).float(), dim=-1)}
            else:
                enc = self.model.encode_texts(tok["input_ids"], attention_mask=tok.get("attention_mask"))
                if self.mode == "vanilla_dora":
                    out = {"emb": enc["emb"]}
                else:
                    with self._frozen_ctx():
                        t0 = extract_pooler_output(base.get_text_features(**tok))
                    out = {
                        "t0": F.normalize(t0.float(), dim=-1),
                        "z_app": enc["z_app"],
                        "z_act": enc["z_act"],
                        "alpha": enc["alpha"].float().reshape(-1, 1),
                    }
            for k, v in out.items():
                parts.setdefault(k, []).append(v.float().cpu())
        return {k: torch.cat(v).numpy() for k, v in parts.items()}


def encode_gallery(enc: Encoder, items: list[tuple], cache: Path, bs: int, workers: int, image_size: int) -> dict:
    if cache.is_file():
        log(f"image cache hit: {cache}")
        return dict(np.load(cache))
    dl = DataLoader(ImageListDataset(items, image_size), batch_size=bs, num_workers=workers, pin_memory=True)
    parts: dict[str, list[np.ndarray]] = {}
    t0 = time.time()
    done = 0
    for pv in dl:
        for k, v in enc.images(pv).items():
            parts.setdefault(k, []).append(v.cpu().numpy().astype(np.float16))
        done += pv.shape[0]
        if (done // bs) % 25 == 0 or done == len(items):
            log(f"images {done}/{len(items)}  {done / max(time.time() - t0, 1e-6):.1f} img/s")
    feats = {k: np.concatenate(v) for k, v in parts.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **feats)
    return feats


# ----------------------------------------------------------------------------- scoring


class TextCache:
    """Encode each distinct string once; build query vectors for any beta afterwards."""

    def __init__(self, enc: Encoder) -> None:
        self.enc = enc
        self.store: dict[str, dict[str, np.ndarray]] = {}

    def get(self, texts: list[str]) -> dict[str, np.ndarray]:
        new = list(dict.fromkeys(t for t in texts if t not in self.store))
        if new:
            feats = self.enc.texts(new)
            for i, t in enumerate(new):
                self.store[t] = {k: v[i] for k, v in feats.items()}
        keys = self.store[texts[0]].keys()
        return {k: np.stack([self.store[t][k] for t in texts]) for k in keys}


def make_encode_fn(tc: TextCache, beta: float | None):
    def fn(texts: list[str]) -> np.ndarray:
        f = tc.get(texts)
        if beta is None:
            return f["emb"]
        a = f["alpha"]
        return np.concatenate([(1 - beta) * f["t0"], beta * (1 - a) * f["z_app"], beta * a * f["z_act"]], axis=1)

    return fn


def component_encode_fn(tc: TextCache, part: str):
    """Query vectors that keep only one M2 component (``app`` or ``act``), for subspace disagreement."""

    def fn(texts: list[str]) -> np.ndarray:
        f = tc.get(texts)
        z = np.zeros_like(f["t0"])
        if part == "app":
            return np.concatenate([z, f["z_app"], np.zeros_like(f["z_act"])], axis=1)
        return np.concatenate([z, np.zeros_like(f["z_app"]), f["z_act"]], axis=1)

    return fn


def stage1_candidates(
    sims: np.ndarray,
    qids: list[str],
    gids: list[str],
    caps: list[str],
    tokenizer,
    k: int,
    gt: list[int] | None = None,
    sims_app: np.ndarray | None = None,
    sims_act: np.ndarray | None = None,
    raw_caps: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Top-``k`` Stage-1 candidate records (``candidates_topK.json`` contract) for routing / reranking.

    Adds ``gt_gallery_id`` / ``gt_rank`` (1-based rank in the full gallery) when ``gt`` is given, so the
    offline reranking sweep can compute exact mAP for queries whose GT lies outside the top ``k``.
    """
    from src.rerank.router import compute_subspace_disagreement
    from src.retrieval.search import build_candidates_records

    order = np.argsort(-sims, axis=1)[:, :k]
    top_scores = np.take_along_axis(sims, order, axis=1)
    disagree = None
    if sims_app is not None and sims_act is not None:
        disagree = compute_subspace_disagreement(sims_app, sims_act, top_k=5)
    tok_lens = [len(tokenizer.encode(c, add_special_tokens=True)) for c in caps]
    recs = build_candidates_records((top_scores, order), qids, gids, tok_lens=tok_lens,
                                    subspace_disagree=disagree, top_k=k)
    for i, r in enumerate(recs):
        r["caption"] = caps[i]
        if raw_caps is not None:
            r["caption_raw"] = raw_caps[i]
        if gt is not None:
            g = int(gt[i])
            r["gt_gallery_id"] = str(gids[g])
            r["gt_rank"] = int((sims[i] > sims[i, g]).sum()) + 1
    return recs


def gallery_matrix(feats: dict[str, np.ndarray], wise: bool) -> np.ndarray:
    if not wise:
        return feats["emb"].astype(np.float32)
    return np.concatenate([feats["v0"], feats["z_app"], feats["z_act"]], axis=1).astype(np.float32)


def evaluate(sims: np.ndarray, gt: list[int], groups: dict[str, np.ndarray], trunc: np.ndarray) -> dict:
    out = compute_retrieval_metrics(sims, gt)
    row = {k: out[k] for k in ("mAP", "R@1", "R@5", "R@10", "collision_pct") if k in out}
    gt_arr = np.asarray(gt)
    for name, mask in (("trunc", trunc), ("short", ~trunc), *groups.items()):
        if mask.any():
            sub = compute_retrieval_metrics(sims[mask], gt_arr[mask].tolist())
            row[f"mAP_{name}"] = sub["mAP"]
    return row


def subsample(data: dict[str, Any], n: int, n_distractors: int = 200) -> dict[str, Any]:
    keep = sorted(set(data["gt"][:n]) | set(range(min(n_distractors, len(data["items"])))))
    remap = {g: i for i, g in enumerate(keep)}
    return {
        "captions": data["captions"][:n],
        "gt": [remap[g] for g in data["gt"][:n]],
        "items": [data["items"][g] for g in keep],
        "gallery_ids": [data["gallery_ids"][g] for g in keep],
        "groups": {k: v[:n] for k, v in data["groups"].items()},
    }


# ----------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default="val_syn_18x,ucc")
    p.add_argument("--manifest", default="data/curated/val_syn_18x_manifest.json")
    p.add_argument("--val-tar-dir", default="data/tars/val")
    p.add_argument("--pab-root", default="data/PAB2025")
    p.add_argument("--model-id", default=DEFAULT_SIGLIP2_MODEL_ID)
    p.add_argument("--checkpoint", default=None, help="WiSEOrthoDoRA .pt (omit for frozen B0/B1).")
    p.add_argument("--name", default=None, help="Model tag in the report (default: frozen / checkpoint stem).")
    p.add_argument("--betas", default="0,0.2,0.35,0.5,0.65,0.8", help="wise_ortho_dora only.")
    p.add_argument("--text-variants", default="raw,lower")
    p.add_argument("--out-dir", default="runs/eval_stage1")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--image-size", type=int, default=384)
    p.add_argument("--dump-topk", type=int, default=0,
                   help="Also write cands_<ds>.json: top-K Stage-1 candidates (lowercased + B1, --dump-beta).")
    p.add_argument("--dump-beta", type=float, default=1.0, help="wise_ortho_dora beta for --dump-topk.")
    p.add_argument("--smoke", type=int, default=0, help="Keep N queries + their GT + 200 distractors (pipeline check).")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type == "cuda" and args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        args.dtype = "float16"  # pre-Ampere GPU (T4)
    dtype = resolve_torch_dtype(args.dtype) if dev.type == "cuda" else torch.float32
    name = args.name or (Path(args.checkpoint).stem if args.checkpoint else "frozen")
    out_dir = Path(args.out_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    enc = Encoder(args.model_id, args.checkpoint, dev, dtype)
    wise = enc.mode == "wise_ortho_dora"
    betas: list[float | None] = [float(b) for b in args.betas.split(",")] if wise else [None]
    tc = TextCache(enc)
    rows: list[dict[str, Any]] = []

    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        if ds == "val_syn_18x":
            data = load_val_syn(Path(args.manifest), Path(args.val_tar_dir))
        elif ds == "ucc":
            data = load_ucc(Path(args.pab_root))
        else:
            raise ValueError(f"unknown dataset {ds!r}")
        if args.smoke:
            data = subsample(data, args.smoke)
        log(f"{ds}: {len(data['captions'])} queries x {len(data['items'])} gallery")
        t_img = time.time()
        feats = encode_gallery(enc, data["items"], out_dir / f"img_{ds}.npz", args.bs, args.workers, args.image_size)
        G = gallery_matrix(feats, wise)
        img_sec = time.time() - t_img

        for variant in args.text_variants.split(","):
            caps = [c.lower() for c in data["captions"]] if variant == "lower" else list(data["captions"])
            trunc = np.array([len(enc.tokenizer.encode(c, add_special_tokens=True)) > 64 for c in caps])
            for mode in LONG_MODES:
                for beta in betas:
                    sims = compute_long_query_sims(caps, G, enc.tokenizer, make_encode_fn(tc, beta), mode=mode)
                    row = {
                        "model": name,
                        "dataset": ds,
                        "text": variant,
                        "long_mode": mode,
                        "beta": beta,
                        **evaluate(sims, data["gt"], data["groups"], trunc),
                    }
                    rows.append(row)
                    log(json.dumps(row))
        rows.append({"model": name, "dataset": ds, "image_encode_sec": round(img_sec, 1)})

        if args.dump_topk:
            caps = [c.lower() for c in data["captions"]]
            mode = "sentence_window_score_mean_max"
            sims = compute_long_query_sims(caps, G, enc.tokenizer, make_encode_fn(tc, args.dump_beta if wise else None),
                                           mode=mode)
            s_app = s_act = None
            if wise:
                s_app = compute_long_query_sims(caps, G, enc.tokenizer, component_encode_fn(tc, "app"), mode=mode)
                s_act = compute_long_query_sims(caps, G, enc.tokenizer, component_encode_fn(tc, "act"), mode=mode)
            recs = stage1_candidates(sims, [str(i) for i in range(len(caps))], data["gallery_ids"], caps,
                                     enc.tokenizer, args.dump_topk, gt=data["gt"], sims_app=s_app, sims_act=s_act,
                                     raw_caps=list(data["captions"]))
            meta = {"dataset": ds, "model": name, "checkpoint": args.checkpoint, "beta": args.dump_beta if wise else None,
                    "long_mode": mode, "text": "lower", "top_k": args.dump_topk, **evaluate(sims, data["gt"], data["groups"],
                    np.array([r["truncated"] for r in recs]))}
            (out_dir / f"cands_{ds}.json").write_text(json.dumps({"meta": meta, "records": recs}))
            log(f"dumped {len(recs)} candidate records -> {out_dir / f'cands_{ds}.json'} ({json.dumps(meta)})")

    report = {"model": name, "checkpoint": args.checkpoint, "device": str(dev), "rows": rows}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    lines = ["| dataset | text | mode | beta | mAP | R@1 | R@5 | mAP trunc | mAP short |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "mAP" in r:
            lines.append(
                f"| {r['dataset']} | {r['text']} | {r['long_mode']} | {r['beta']} | {r['mAP']:.2f} | {r['R@1']:.2f} | "
                f"{r['R@5']:.2f} | {r.get('mAP_trunc', float('nan')):.2f} | {r.get('mAP_short', float('nan')):.2f} |"
            )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
