"""Training pipeline & CLI for M1 (vanilla DoRA) and M2 (WiSE-Ortho-DoRA)."""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import tarfile
import time
from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from src.models.losses import (
    WiSEOrthoLoss,
    appearance_infonce_loss,
    kl_distillation_loss,
)
from src.models.siglip2_wrapper import (
    DEFAULT_SIGLIP2_MODEL_ID,
    load_siglip2_backbone,
    resolve_torch_dtype,
    set_gradient_checkpointing,
)
from src.models.wise_ortho_dora import ModelMode, WiSEOrthoDoRA

IMAGE_EXTS = {"jpg", "jpeg", "png", "webp", "bmp"}


@dataclass
class TrainConfig:
    """Configuration for M1/M2 training runs."""

    model_id: str = DEFAULT_SIGLIP2_MODEL_ID
    mode: ModelMode = "wise_ortho_dora"
    tar_dir: str = ""
    counterfactual_parquet: str | None = None
    cf_given_prob: float = 1.0
    frozen_img_embs: str | None = None
    frozen_txt_embs: str | None = None
    frozen_ids_json: str | None = None
    output_dir: str = "runs/m2_wise_ortho_dora"
    resume: str | None = None
    hub_repo: str | None = None
    hub_subdir: str | None = None
    dtype: str = "bfloat16"
    epochs: int = 2
    batch_size: int = 32
    grad_accum: int = 4
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    max_steps: int | None = None
    max_text_len: int = 64
    image_size: int = 384
    num_workers: int = 2
    n_dora_layers: int = 6
    dora_r: int = 16
    dora_alpha: int = 32
    dora_dropout: float = 0.05
    beta: float = 0.5
    lambda1: float = 0.5
    lambda2: float = 0.5
    margin: float = 0.25
    temp: float = 0.07
    grad_checkpointing: bool = False
    augment: bool = True
    log_every: int = 10
    save_every: int = 500
    seed: int = 42


class CCTVAugmentation:
    """Mild CCTV-domain visual augmentations (crop/resize, blur, JPEG 40-85).

    Explicitly avoids text paraphrasing and synthetic watermarks.
    """

    def __init__(
        self,
        image_size: int = 384,
        crop_scale: tuple[float, float] = (0.8, 1.0),
        blur_prob: float = 0.3,
        jpeg_prob: float = 0.5,
        jpeg_quality: tuple[int, int] = (40, 85),
        mean: Sequence[float] = (0.5, 0.5, 0.5),
        std: Sequence[float] = (0.5, 0.5, 0.5),
        enabled: bool = True,
    ) -> None:
        self.image_size = int(image_size)
        self.crop_scale = crop_scale
        self.blur_prob = float(blur_prob)
        self.jpeg_prob = float(jpeg_prob)
        self.jpeg_quality = jpeg_quality
        self.mean = list(mean)
        self.std = list(std)
        self.enabled = bool(enabled)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        img = image.convert("RGB")
        if self.enabled:
            w, h = img.size
            area = w * h
            scale = random.uniform(self.crop_scale[0], self.crop_scale[1])
            target_area = max(1.0, area * scale)
            aspect = random.uniform(0.85, 1.15)
            cw = max(1, min(w, int(round(math.sqrt(target_area * aspect)))))
            ch = max(1, min(h, int(round(math.sqrt(target_area / aspect)))))
            top = random.randint(0, max(0, h - ch))
            left = random.randint(0, max(0, w - cw))
            img = TF.resized_crop(
                img,
                top=top,
                left=left,
                height=ch,
                width=cw,
                size=[self.image_size, self.image_size],
                interpolation=TF.InterpolationMode.BICUBIC,
            )
            if random.random() < self.blur_prob:
                radius = random.uniform(0.2, 1.2)
                img = img.filter(ImageFilter.GaussianBlur(radius=radius))
            if random.random() < self.jpeg_prob:
                quality = random.randint(self.jpeg_quality[0], self.jpeg_quality[1])
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=quality)
                buf.seek(0)
                img = Image.open(buf).convert("RGB")
        else:
            img = TF.resize(
                img,
                [self.image_size, self.image_size],
                interpolation=TF.InterpolationMode.BICUBIC,
            )

        tensor = TF.to_tensor(img)
        return TF.normalize(tensor, mean=self.mean, std=self.std)


def load_counterfactual_index(parquet_path: str | Path) -> dict[str, list[str]]:
    """Load mined counterfactual mapping ``{anchor_id -> [cf_id, ...]}`` from parquet."""
    import pyarrow.parquet as pq

    table = pq.read_table(Path(parquet_path))
    cols = set(table.column_names)

    anchor_col = next(
        (c for c in ("image_id", "anchor_id", "anchor_image_id", "image", "anchor_image") if c in cols),
        None,
    )
    if anchor_col is None:
        raise ValueError(f"Cannot locate anchor ID column in {parquet_path}; found {sorted(cols)}.")

    list_col = next(
        (c for c in ("cf_image_ids", "cf_ids", "counterfactual_ids", "neg_image_ids", "neg_ids") if c in cols),
        None,
    )
    scalar_col = next(
        (c for c in ("cf_image_id", "cf_id", "counterfactual_id", "neg_image_id", "neg_id") if c in cols),
        None,
    )

    records = table.to_pylist()
    mapping: dict[str, list[str]] = {}
    for row in records:
        anchor = str(row[anchor_col])
        cands: list[str] = []
        if list_col is not None and row[list_col] is not None:
            cands.extend(str(x) for x in row[list_col] if x is not None)
        elif scalar_col is not None and row[scalar_col] is not None:
            cands.append(str(row[scalar_col]))
        else:
            for k_col in ("cf_1", "cf_2", "cf_3", "neg_1", "neg_2", "neg_3"):
                if k_col in row and row[k_col] is not None:
                    cands.append(str(row[k_col]))
        if cands:
            mapping.setdefault(anchor, []).extend(cands)
    return mapping


def load_given_counterfactuals(parquet_path: str | Path) -> dict[str, str]:
    """Return ``{anchor_id -> given_cf_id}`` for rows whose ``cf_is_given`` flags a dataset-provided twin.

    Merged indices (``scripts/merge_counterfactuals.py``) store PAB2025 ``hard_i_id`` partners first and
    flag them in a ``cf_is_given`` list column; indices without that column yield an empty map.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(Path(parquet_path))
    if "cf_is_given" not in table.column_names:
        return {}
    given: dict[str, str] = {}
    for row in table.select(["image_id", "cf_image_ids", "cf_is_given"]).to_pylist():
        for cid, flag in zip(row["cf_image_ids"] or [], row["cf_is_given"] or []):
            if flag:
                given[str(row["image_id"])] = str(cid)
                break
    return given


def _discover_tar_files(tar_source: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(tar_source, (str, Path)):
        p = Path(tar_source)
        if p.is_file():
            return [p]
        if p.is_dir():
            tars = sorted(p.glob("*.tar"))
            if not tars:
                raise FileNotFoundError(f"No .tar files found in directory {p}.")
            return tars
        matched = sorted(Path().glob(str(tar_source)))
        if matched:
            return matched
        raise FileNotFoundError(f"Tar source does not exist: {tar_source}")
    return [Path(x) for x in tar_source]


class WebDatasetCounterfactualDataset(Dataset[dict[str, Any]]):
    """Indexed WebDataset `.tar` dataset with O(1) counterfactual lookup and cached frozen embeddings."""

    def __init__(
        self,
        tar_source: str | Path | Sequence[str | Path],
        transform: CCTVAugmentation | None = None,
        counterfactual_map: dict[str, list[str]] | None = None,
        frozen_img_embs_path: str | Path | None = None,
        frozen_txt_embs_path: str | Path | None = None,
        frozen_ids_json: str | Path | None = None,
        given_cf_map: dict[str, str] | None = None,
        given_cf_prob: float = 1.0,
    ) -> None:
        self.tar_paths = _discover_tar_files(tar_source)
        self.transform = transform or CCTVAugmentation(enabled=False)
        self.counterfactual_map = counterfactual_map or {}
        # Dataset-provided (true) twins are drawn with probability ``given_cf_prob``; otherwise the
        # twin is drawn uniformly from all valid candidates (given + mined).
        self.given_cf_map = given_cf_map or {}
        self.given_cf_prob = float(given_cf_prob)

        # Index tar members by sample key so any counterfactual image can be fetched via O(1) seek.
        self.samples: list[dict[str, Any]] = []
        self.id_to_index: dict[str, int] = {}

        for tar_path in self.tar_paths:
            grouped: dict[str, dict[str, tuple[int, int]]] = {}
            with tarfile.open(tar_path, "r") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    stem, _, ext = member.name.rpartition(".")
                    if not stem:
                        continue
                    ext_l = ext.lower()
                    entry = grouped.setdefault(stem, {})
                    if ext_l == "json":
                        entry["json"] = (member.offset_data, member.size)
                    elif ext_l in IMAGE_EXTS:
                        entry["img"] = (member.offset_data, member.size)

            with tar_path.open("rb") as fh:
                for key, locs in grouped.items():
                    if "img" not in locs or "json" not in locs:
                        continue
                    j_off, j_size = locs["json"]
                    fh.seek(j_off)
                    meta = json.loads(fh.read(j_size).decode("utf-8"))
                    sample_id = str(meta.get("image_id") or meta.get("image") or key)
                    caption = str(meta.get("caption") or meta.get("text") or "")
                    idx = len(self.samples)
                    self.samples.append(
                        {
                            "key": key,
                            "sample_id": sample_id,
                            "image_path": str(meta.get("image", "")),
                            "caption": caption,
                            "tar_path": tar_path,
                            "img_offset": locs["img"][0],
                            "img_size": locs["img"][1],
                        }
                    )
                    self.id_to_index[sample_id] = idx
                    self.id_to_index[key] = idx
                    if meta.get("image"):
                        self.id_to_index[str(meta["image"])] = idx

        self.frozen_img_embs = (
            np.load(frozen_img_embs_path, mmap_mode="r") if frozen_img_embs_path else None
        )
        self.frozen_txt_embs = (
            np.load(frozen_txt_embs_path, mmap_mode="r") if frozen_txt_embs_path else None
        )
        self.frozen_id_to_row: dict[str, int] | None = None
        if frozen_ids_json is not None:
            ids = json.loads(Path(frozen_ids_json).read_text(encoding="utf-8"))
            self.frozen_id_to_row = {str(sid): i for i, sid in enumerate(ids)}

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _read_pil_from_tar(sample: dict[str, Any]) -> Image.Image:
        with Path(sample["tar_path"]).open("rb") as fh:
            fh.seek(sample["img_offset"])
            raw_bytes = fh.read(sample["img_size"])
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")

    def _lookup_frozen_row(self, idx: int, sample: dict[str, Any]) -> int | None:
        if self.frozen_id_to_row is not None:
            for cand in (sample["sample_id"], sample["key"], sample["image_path"]):
                if cand in self.frozen_id_to_row:
                    return self.frozen_id_to_row[cand]
            return None
        return idx

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        img = self._read_pil_from_tar(sample)
        pixel_values = self.transform(img)

        cf_candidates: list[str] = []
        given_cf: str | None = None
        for cand_key in (sample["sample_id"], sample["key"], sample["image_path"]):
            if cand_key in self.counterfactual_map:
                cf_candidates = self.counterfactual_map[cand_key]
                given_cf = self.given_cf_map.get(cand_key)
                break

        valid_cf_indices = [
            self.id_to_index[cid]
            for cid in cf_candidates
            if cid in self.id_to_index and self.id_to_index[cid] != idx
        ]
        given_idx = self.id_to_index.get(given_cf) if given_cf is not None else None
        if given_idx is not None and given_idx != idx and random.random() < self.given_cf_prob:
            valid_cf_indices = [given_idx]
        if valid_cf_indices:
            cf_idx = random.choice(valid_cf_indices)
            cf_img = self._read_pil_from_tar(self.samples[cf_idx])
            cf_pixel_values = self.transform(cf_img)
            has_cf = True
        else:
            cf_pixel_values = torch.zeros_like(pixel_values)
            has_cf = False

        item: dict[str, Any] = {
            "pixel_values": pixel_values,
            "cf_pixel_values": cf_pixel_values,
            "has_cf": has_cf,
            "caption": sample["caption"],
        }

        row_idx = self._lookup_frozen_row(idx, sample)
        if row_idx is not None:
            if self.frozen_img_embs is not None:
                item["v0"] = torch.from_numpy(np.array(self.frozen_img_embs[row_idx], dtype=np.float32))
            if self.frozen_txt_embs is not None:
                item["t0"] = torch.from_numpy(np.array(self.frozen_txt_embs[row_idx], dtype=np.float32))

        return item


def make_collate_fn(tokenizer: Any = None, max_text_len: int = 64):
    """Build a DataLoader collate function that tokenizes captions when a tokenizer is supplied."""

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "pixel_values": torch.stack([b["pixel_values"] for b in batch], dim=0),
            "cf_pixel_values": torch.stack([b["cf_pixel_values"] for b in batch], dim=0),
            "has_cf": torch.tensor([bool(b["has_cf"]) for b in batch], dtype=torch.bool),
        }
        if "input_ids" in batch[0]:
            out["input_ids"] = torch.stack([b["input_ids"] for b in batch], dim=0)
            if "attention_mask" in batch[0]:
                out["attention_mask"] = torch.stack([b["attention_mask"] for b in batch], dim=0)
        elif tokenizer is not None:
            toks = tokenizer(
                # SigLIP2 was trained on lowercased text; its Gemma tokenizer does not lowercase.
                [b["caption"].lower() for b in batch],
                # SigLIP2 pools the last token, so it must see fixed-length padding (as in pre-training).
                padding="max_length",
                truncation=True,
                max_length=max_text_len,
                return_tensors="pt",
            )
            out["input_ids"] = toks["input_ids"]
            if "attention_mask" in toks:
                out["attention_mask"] = toks["attention_mask"]
        else:
            raise ValueError("Batch items must contain `input_ids` when `tokenizer` is None.")

        if "v0" in batch[0]:
            out["v0"] = torch.stack([b["v0"] for b in batch], dim=0)
        if "t0" in batch[0]:
            out["t0"] = torch.stack([b["t0"] for b in batch], dim=0)
        return out

    return collate_fn


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a cosine decay LR scheduler with linear warmup."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, int(warmup_steps))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if step >= total_steps:
            return min_lr_ratio
        denom = max(1, total_steps - warmup_steps)
        progress = float(step - warmup_steps) / float(denom)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def mirror_to_hf_hub(
    output_dir: Path, hub_repo: str, token: str | None = None, path_in_repo: str | None = None
) -> None:
    """Upload checkpoints, metrics, and config to a Hugging Face Hub repository.

    ``path_in_repo`` puts the run in a folder of a shared repo (e.g. the team repo
    ``tungnguyenlam/cvaicity-models`` with one folder per model). A missing repo is created private.
    """
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(hub_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(output_dir),
        repo_id=hub_repo,
        repo_type="model",
        path_in_repo=path_in_repo,
        allow_patterns=["*.pt", "*.jsonl", "*.yaml"],
    )


def _compute_batch_loss(
    model: WiSEOrthoDoRA,
    batch: dict[str, Any],
    loss_fn: WiSEOrthoLoss,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    pixel_values = batch["pixel_values"].to(device, non_blocking=True)
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    attention_mask = (
        batch["attention_mask"].to(device, non_blocking=True)
        if "attention_mask" in batch and batch["attention_mask"] is not None
        else None
    )
    v0 = batch["v0"].to(device, non_blocking=True) if "v0" in batch else None
    t0 = batch["t0"].to(device, non_blocking=True) if "t0" in batch else None
    scale = model.logit_scale.exp().clamp(max=100.0)

    if model.mode == "vanilla_dora":
        img_out = model.encode_images(pixel_values)
        txt_out = model.encode_texts(input_ids, attention_mask=attention_mask)
        l_app = appearance_infonce_loss(img_out["emb"], txt_out["emb"], logit_scale=scale)
        if loss_fn.lambda2 > 0.0:
            v0_ref = img_out["raw"].detach() if v0 is None else F.normalize(v0.float(), dim=-1, eps=1e-6)
            t0_ref = txt_out["raw"].detach() if t0 is None else F.normalize(t0.float(), dim=-1, eps=1e-6)
            student_sims = txt_out["emb"] @ img_out["emb"].T
            teacher_sims = t0_ref @ v0_ref.T
            l_kl = kl_distillation_loss(student_sims, teacher_sims, temp=loss_fn.temp)
        else:
            l_kl = torch.zeros((), dtype=torch.float32, device=device)
        total = l_app + loss_fn.lambda2 * l_kl
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_app": float(l_app.detach().item()),
            "loss_act": 0.0,
            "loss_kl": float(l_kl.detach().item()),
        }
        return total, metrics

    bsz = pixel_values.shape[0]
    has_cf = batch.get("has_cf")
    cf_pixels = batch.get("cf_pixel_values")
    use_cf = cf_pixels is not None and (has_cf is None or bool(has_cf.any().item()))

    if use_cf and cf_pixels is not None:
        cf_pixels = cf_pixels.to(device, non_blocking=True)
        all_pixels = torch.cat([pixel_values, cf_pixels], dim=0)
        img_all = model.encode_images(all_pixels)
        z_app_img, z_app_cf = img_all["z_app"][:bsz], img_all["z_app"][bsz:]
        z_act_img, z_act_cf = img_all["z_act"][:bsz], img_all["z_act"][bsz:]
        raw_img = img_all["raw"][:bsz]
    else:
        img_anc = model.encode_images(pixel_values)
        z_app_img = img_anc["z_app"]
        z_act_img = img_anc["z_act"]
        raw_img = img_anc["raw"]
        z_app_cf = None
        z_act_cf = None

    txt_out = model.encode_texts(input_ids, attention_mask=attention_mask, t0=t0)
    v0_ref = raw_img.detach() if v0 is None else F.normalize(v0.float(), dim=-1, eps=1e-6)
    t0_ref = txt_out["raw"].detach() if t0 is None else F.normalize(t0.float(), dim=-1, eps=1e-6)

    e_img = model.compose_wise_embedding(
        v0_ref,
        z_app_img,
        z_act_img,
        alpha=txt_out["alpha"].detach(),
    )
    e_txt = model.compose_wise_embedding(
        t0_ref,
        txt_out["z_app"],
        txt_out["z_act"],
        alpha=txt_out["alpha"],
    )
    student_sims = e_txt @ e_img.T
    teacher_sims = t0_ref @ v0_ref.T

    cf_valid = has_cf.to(device, non_blocking=True) if has_cf is not None else None
    return loss_fn(
        img_app=z_app_img,
        txt_app=txt_out["z_app"],
        img_act=z_act_img,
        txt_act=txt_out["z_act"],
        student_sims=student_sims,
        teacher_sims=teacher_sims,
        logit_scale=scale,
        cf_img_app=z_app_cf,
        cf_img_act=z_act_cf,
        cf_valid_mask=cf_valid,
    )


def run_training_steps(
    model: WiSEOrthoDoRA,
    dataloader: Iterable[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None = None,
    loss_fn: WiSEOrthoLoss | None = None,
    *,
    device: torch.device | str = "cpu",
    dtype: str | torch.dtype = "float32",
    max_steps: int | None = None,
    epochs: int = 1,
    grad_accum: int = 1,
    max_grad_norm: float = 1.0,
    output_dir: str | Path | None = None,
    log_every: int = 1,
    save_every: int = 0,
    start_epoch: int = 0,
    start_step: int = 0,
    scaler: torch.amp.GradScaler | None = None,
    hub_repo: str | None = None,
    hub_token: str | None = None,
    hub_subdir: str | None = None,
) -> dict[str, Any]:
    """Execute training epochs/steps with AMP, grad accumulation, JSONL logging, and checkpointing."""
    if grad_accum <= 0:
        raise ValueError(f"grad_accum must be positive, got {grad_accum}.")

    dev = torch.device(device)
    torch_dtype = resolve_torch_dtype(dtype)
    use_fp16_amp = torch_dtype == torch.float16
    use_bf16_amp = torch_dtype == torch.bfloat16

    model.to(dev)
    if use_fp16_amp:
        model.cast_trainable_to_fp32()
        if scaler is None:
            scaler = torch.amp.GradScaler(dev.type, init_scale=256.0, enabled=(dev.type == "cuda"))

    loss_fn = loss_fn or WiSEOrthoLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    out_path = Path(output_dir) if output_dir is not None else None
    metrics_path: Path | None = None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        metrics_path = out_path / "metrics.jsonl"

    global_step = int(start_step)
    micro_step = 0
    accum_metrics: dict[str, float] = {}
    metrics_history: list[dict[str, Any]] = []
    last_ckpt_path: Path | None = None

    model.train()
    optimizer.zero_grad(set_to_none=True)
    stop_early = False

    for epoch in range(start_epoch, epochs):
        t_step_start = time.perf_counter()
        for batch in dataloader:
            autocast_ctx = (
                torch.amp.autocast(device_type=dev.type, dtype=torch.float16)
                if (use_fp16_amp and dev.type == "cuda")
                else (
                    torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16)
                    if use_bf16_amp
                    else nullcontext()
                )
            )
            with autocast_ctx:
                loss, batch_metrics = _compute_batch_loss(model, batch, loss_fn, dev)
                loss_scaled = loss / float(grad_accum)

            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            for k, v in batch_metrics.items():
                accum_metrics[k] = accum_metrics.get(k, 0.0) + float(v)
            micro_step += 1

            if micro_step % grad_accum != 0:
                continue

            if scaler is not None and scaler.is_enabled():
                scaler.unscale_(optimizer)

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item())

            if scaler is not None and scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            step_ms = (time.perf_counter() - t_step_start) * 1000.0
            t_step_start = time.perf_counter()

            averaged = {k: round(v / float(grad_accum), 6) for k, v in accum_metrics.items()}
            accum_metrics.clear()

            record: dict[str, Any] = {
                "step": global_step,
                "epoch": epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "grad_norm": round(grad_norm, 6),
                "step_ms": round(step_ms, 2),
                **averaged,
            }
            if dev.type == "cuda":
                record["vram_peak_gb"] = round(torch.cuda.max_memory_allocated(dev) / 1e9, 2)
            metrics_history.append(record)

            if global_step % max(1, log_every) == 0:
                print(json.dumps(record), flush=True)
                if metrics_path is not None:
                    with metrics_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(record) + "\n")

            if out_path is not None and save_every > 0 and (global_step % save_every == 0):
                ckpt_file = out_path / f"checkpoint_step_{global_step:07d}.pt"
                last_ckpt_path = model.save_checkpoint(
                    ckpt_file,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler if (scaler is not None and scaler.is_enabled()) else None,
                    epoch=epoch,
                    global_step=global_step,
                )
                latest_file = out_path / "checkpoint_latest.pt"
                model.save_checkpoint(
                    latest_file,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler if (scaler is not None and scaler.is_enabled()) else None,
                    epoch=epoch,
                    global_step=global_step,
                )
                if hub_repo:
                    mirror_to_hf_hub(out_path, hub_repo, token=hub_token, path_in_repo=hub_subdir)

            if max_steps is not None and global_step >= max_steps:
                stop_early = True
                break

        if stop_early:
            break

    # Flush trailing micro-batch gradients if epoch ended mid-accumulation and max_steps not reached.
    if not stop_early and micro_step % grad_accum != 0:
        rem = micro_step % grad_accum
        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item())
        if scaler is not None and scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        averaged = {k: round(v / float(rem), 6) for k, v in accum_metrics.items()}
        accum_metrics.clear()
        record = {
            "step": global_step,
            "epoch": max(start_epoch, epochs - 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "grad_norm": round(grad_norm, 6),
            **averaged,
        }
        metrics_history.append(record)
        if metrics_path is not None:
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

    if out_path is not None:
        last_ckpt_path = model.save_checkpoint(
            out_path / "checkpoint_latest.pt",
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if (scaler is not None and scaler.is_enabled()) else None,
            epoch=epochs,
            global_step=global_step,
        )
        if hub_repo:
            mirror_to_hf_hub(out_path, hub_repo, token=hub_token, path_in_repo=hub_subdir)

    return {
        "global_step": global_step,
        "metrics_history": metrics_history,
        "last_checkpoint_path": str(last_ckpt_path) if last_ckpt_path is not None else None,
        "metrics_path": str(metrics_path) if metrics_path is not None else None,
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_from_config(cfg: TrainConfig) -> dict[str, Any]:
    """Build model, dataset, optimizer/scheduler, and execute full training from ``TrainConfig``."""
    _seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = resolve_torch_dtype(cfg.dtype)
    if device.type == "cpu" and torch_dtype == torch.float16:
        torch_dtype = torch.float32

    backbone, tokenizer, _ = load_siglip2_backbone(
        model_id=cfg.model_id,
        dtype=torch_dtype,
        device=device,
        freeze=True,
    )
    model = WiSEOrthoDoRA(
        backbone=backbone,
        mode=cfg.mode,
        beta=cfg.beta,
        n_dora_layers=cfg.n_dora_layers,
        dora_r=cfg.dora_r,
        dora_alpha=cfg.dora_alpha,
        dora_dropout=cfg.dora_dropout,
        keep_trainable_fp32=(torch_dtype == torch.float16),
    ).to(device)

    if cfg.grad_checkpointing:
        set_gradient_checkpointing(model.backbone, True)

    cf_map = load_counterfactual_index(cfg.counterfactual_parquet) if cfg.counterfactual_parquet else {}
    given_map = load_given_counterfactuals(cfg.counterfactual_parquet) if cfg.counterfactual_parquet else {}
    dataset = WebDatasetCounterfactualDataset(
        tar_source=cfg.tar_dir,
        transform=CCTVAugmentation(image_size=cfg.image_size, enabled=cfg.augment),
        counterfactual_map=cf_map,
        frozen_img_embs_path=cfg.frozen_img_embs,
        frozen_txt_embs_path=cfg.frozen_txt_embs,
        frozen_ids_json=cfg.frozen_ids_json,
        given_cf_map=given_map,
        given_cf_prob=cfg.cf_given_prob,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(dataset) >= cfg.batch_size),
        collate_fn=make_collate_fn(tokenizer=tokenizer, max_text_len=cfg.max_text_len),
    )

    steps_per_epoch = max(1, len(dataloader) // max(1, cfg.grad_accum))
    total_steps = cfg.max_steps if cfg.max_steps is not None else steps_per_epoch * cfg.epochs
    warmup_steps = int(round(cfg.warmup_ratio * total_steps))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = build_cosine_scheduler(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)
    scaler = (
        torch.amp.GradScaler("cuda", init_scale=256.0)
        if (torch_dtype == torch.float16 and device.type == "cuda")
        else None
    )

    start_epoch = 0
    start_step = 0
    if cfg.resume:
        ckpt_meta = model.load_checkpoint(
            cfg.resume,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location=device,
            restore_rng=True,
        )
        start_epoch = ckpt_meta["epoch"]
        start_step = ckpt_meta["global_step"]

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False), encoding="utf-8")

    loss_fn = WiSEOrthoLoss(
        lambda1=cfg.lambda1,
        lambda2=cfg.lambda2,
        margin=cfg.margin,
        temp=cfg.temp,
    )
    return run_training_steps(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        device=device,
        dtype=torch_dtype,
        # Bound by the schedule length so a resumed run (which restarts its epoch) still stops on time.
        max_steps=total_steps,
        epochs=cfg.epochs,
        grad_accum=cfg.grad_accum,
        max_grad_norm=cfg.max_grad_norm,
        output_dir=out_dir,
        log_every=cfg.log_every,
        save_every=cfg.save_every,
        start_epoch=start_epoch,
        start_step=start_step,
        scaler=scaler,
        hub_repo=cfg.hub_repo,
        hub_subdir=cfg.hub_subdir,
    )


def parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    """Parse CLI flags into a ``TrainConfig``."""
    parser = argparse.ArgumentParser(description="Train M1 (vanilla DoRA) or M2 (WiSE-Ortho-DoRA).")
    parser.add_argument("--model-id", type=str, default=DEFAULT_SIGLIP2_MODEL_ID)
    parser.add_argument("--mode", type=str, default="wise_ortho_dora", choices=["wise_ortho_dora", "vanilla_dora"])
    parser.add_argument("--tar-dir", type=str, required=True, help="Directory or glob of WebDataset .tar shards.")
    parser.add_argument("--counterfactual-parquet", type=str, default=None)
    parser.add_argument(
        "--cf-given-prob", type=float, default=1.0,
        help="Probability of using the dataset-provided twin when one exists (else uniform over all twins).",
    )
    parser.add_argument("--frozen-img-embs", type=str, default=None)
    parser.add_argument("--frozen-txt-embs", type=str, default=None)
    parser.add_argument("--frozen-ids-json", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="runs/m2_wise_ortho_dora")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--hub-repo", type=str, default=None)
    parser.add_argument("--hub-subdir", type=str, default=None,
                        help="Folder inside --hub-repo, e.g. --hub-repo tungnguyenlam/cvaicity-models --hub-subdir m4.")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-text-len", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--n-dora-layers", type=int, default=6)
    parser.add_argument("--dora-r", type=int, default=16)
    parser.add_argument("--dora-alpha", type=int, default=32)
    parser.add_argument("--dora-dropout", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--lambda1", type=float, default=0.5)
    parser.add_argument("--lambda2", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.25)
    parser.add_argument("--temp", type=float, default=0.07)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)

    ns = parser.parse_args(argv)
    return TrainConfig(
        model_id=ns.model_id,
        mode=ns.mode,
        tar_dir=ns.tar_dir,
        counterfactual_parquet=ns.counterfactual_parquet,
        cf_given_prob=ns.cf_given_prob,
        frozen_img_embs=ns.frozen_img_embs,
        frozen_txt_embs=ns.frozen_txt_embs,
        frozen_ids_json=ns.frozen_ids_json,
        output_dir=ns.output_dir,
        resume=ns.resume,
        hub_repo=ns.hub_repo,
        hub_subdir=ns.hub_subdir,
        dtype=ns.dtype,
        epochs=ns.epochs,
        batch_size=ns.batch_size,
        grad_accum=ns.grad_accum,
        lr=ns.lr,
        weight_decay=ns.weight_decay,
        warmup_ratio=ns.warmup_ratio,
        max_grad_norm=ns.max_grad_norm,
        max_steps=ns.max_steps,
        max_text_len=ns.max_text_len,
        image_size=ns.image_size,
        num_workers=ns.num_workers,
        n_dora_layers=ns.n_dora_layers,
        dora_r=ns.dora_r,
        dora_alpha=ns.dora_alpha,
        dora_dropout=ns.dora_dropout,
        beta=ns.beta,
        lambda1=ns.lambda1,
        lambda2=ns.lambda2,
        margin=ns.margin,
        temp=ns.temp,
        grad_checkpointing=ns.grad_checkpointing,
        augment=not ns.no_augment,
        log_every=ns.log_every,
        save_every=ns.save_every,
        seed=ns.seed,
    )


def main() -> None:
    cfg = parse_args()
    summary = train_from_config(cfg)
    print(json.dumps({k: v for k, v in summary.items() if k != "metrics_history"}, indent=2))


if __name__ == "__main__":
    main()
