"""LoRA fine-tuning of Qwen3-VL-Reranker-2B with listwise hard-negative groups.

Training keeps the M3 inference prompt and score (``<Instruct>`` + ``<Query>`` + one image, last hidden state
dotted with ``w_yes - w_no``), so a fine-tuned model is a drop-in replacement in every rerank script.

One training example is a group: a caption, its own image (index 0) and ``G - 1`` negative images. The loss is
softmax cross-entropy over the ``G`` yes/no logits of the group (the positive must score highest), plus an
optional pointwise BCE term. Negatives per group, from the 200k train core-set:
  - one counterfactual twin (same scene, different action) with probability ``cf_prob``,
  - ``n_random`` random images,
  - the rest drawn from the anchor's hard pool: the frozen SigLIP2 caption -> image top-``pool`` with two
    false-negative guards (caption-caption cosine and image-image cosine below a threshold).
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import shutil
import tarfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.rerank.qwen_reranker import (
    DEFAULT_RERANK_INSTRUCT,
    DEFAULT_RERANKER_MODEL_ID,
    SYSTEM_PROMPT,
    QwenVLReranker,
    resize_for_qwen3,
)
from src.rerank.query_parse import chat_inputs

IMAGE_EXTS = ("webp", "jpg", "jpeg", "png")
LORA_TEXT_TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
LORA_VISION_TARGETS = r".*visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc(1|2))"


# ----------------------------------------------------------------------------- images and captions


class ImageStore:
    """Read train images by ``image_id`` from the core-set zip or from a directory of WebDataset tars.

    File handles are opened lazily per process, so the store can be shared with DataLoader workers and threads.
    """

    def __init__(self, index: dict[str, tuple[str, str, int, int]]) -> None:
        # image_id -> (kind, path, offset or 0, size or 0); kind is "zip" (member name in path) or "tar"
        self.index = index
        self._handles: dict[str, Any] = {}
        self._pid = os.getpid()

    @classmethod
    def from_zip(cls, zip_path: str | Path) -> "ImageStore":
        index = {}
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                stem, _, ext = name.rpartition(".")
                if ext.lower() in IMAGE_EXTS:
                    index[stem.rsplit("/", 1)[-1]] = ("zip", f"{zip_path}::{name}", 0, 0)
        return cls(index)

    @classmethod
    def from_tars(cls, tar_dir: str | Path) -> "ImageStore":
        index = {}
        for tp in sorted(Path(tar_dir).glob("*.tar")):
            with tarfile.open(tp) as tf:
                for m in tf:
                    stem, _, ext = m.name.rpartition(".")
                    if m.isfile() and ext.lower() in IMAGE_EXTS:
                        index[stem] = ("tar", str(tp), m.offset_data, m.size)
        return cls(index)

    def __contains__(self, image_id: str) -> bool:
        return image_id in self.index

    def __len__(self) -> int:
        return len(self.index)

    def _handle(self, path: str, kind: str) -> Any:
        if os.getpid() != self._pid:
            self._handles, self._pid = {}, os.getpid()
        if path not in self._handles:
            # tar members are read with os.pread (no shared file position), so threads can share the fd
            self._handles[path] = zipfile.ZipFile(path) if kind == "zip" else os.open(path, os.O_RDONLY)
        return self._handles[path]

    def read_bytes(self, image_id: str) -> bytes:
        kind, path, offset, size = self.index[image_id]
        if kind == "zip":
            zip_path, member = path.split("::", 1)
            return self._handle(zip_path, kind).read(member)
        return os.pread(self._handle(path, kind), size, offset)

    def get(self, image_id: str) -> Image.Image:
        with Image.open(io.BytesIO(self.read_bytes(image_id))) as im:
            return im.convert("RGB")


def load_train_rows(zip_path: str | Path | None = None, tar_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Caption rows ``{image_id, caption, action_norm, scene_norm}`` from the core-set zip or a tar directory."""
    keep = ("image_id", "caption", "action_norm", "scene_norm", "is_anomaly")
    rows: list[dict[str, Any]] = []
    if zip_path is not None:
        with zipfile.ZipFile(zip_path) as zf:
            for line in zf.read("annotations.jsonl").decode("utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows.append({k: r.get(k) for k in keep})
    elif tar_dir is not None:
        for tp in sorted(Path(tar_dir).glob("*.tar")):
            with tarfile.open(tp) as tf:
                for m in tf:
                    if m.isfile() and m.name.endswith(".json"):
                        r = json.loads(tf.extractfile(m).read())
                        rows.append({k: r.get(k) for k in keep})
    else:
        raise ValueError("give zip_path or tar_dir")
    for r in rows:
        r["image_id"] = str(r["image_id"])
        r["caption"] = str(r["caption"] or "")
    return rows


def cctv_degrade(im: Image.Image, rng: random.Random) -> Image.Image:
    """Make a clean synthetic frame look like a low-quality CCTV frame (downscale, JPEG, sometimes gray)."""
    w, h = im.size
    s = rng.uniform(0.35, 0.75)
    im = im.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    if rng.random() < 0.15:
        im = im.convert("L").convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format = "JPEG", quality = rng.randint(25, 75))
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert("RGB")


# ----------------------------------------------------------------------------- hard negatives


@torch.no_grad()
def mine_hard_pool(
    txt_embs: np.ndarray,
    img_embs: np.ndarray,
    anchors: Sequence[int],
    pool: int = 32,
    max_text_cos: float = 0.9,
    max_img_cos: float = 0.97,
    device: str | torch.device = "cpu",
    chunk: int = 2048,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Per anchor row, the top-``pool`` images for its caption (frozen embeddings), excluding the anchor itself
    and candidates whose caption or image is nearly identical to the anchor's (likely false negatives).

    Rows of ``txt_embs`` and ``img_embs`` describe the same samples and must be L2-normalised.
    Returns ``(len(anchors), pool)`` row indices (``-1`` padded) and mining stats.
    """
    T = torch.from_numpy(np.ascontiguousarray(txt_embs)).to(device)
    V = torch.from_numpy(np.ascontiguousarray(img_embs)).to(device)
    if device != "cpu" and torch.device(device).type == "cuda":
        T, V = T.half(), V.half()
    else:
        T, V = T.float(), V.float()
    anchors_t = torch.as_tensor(np.asarray(anchors, dtype=np.int64), device = device)
    # a few extra candidates per row so that the guards can still leave ``pool`` survivors
    k = min(pool * 2 + 1, V.shape[0])
    out = np.full((len(anchors), pool), -1, dtype=np.int64)
    gt_rank1 = 0
    n_guard_text = n_guard_img = 0
    for s in range(0, len(anchors), chunk):
        a = anchors_t[s : s + chunk]
        sims = (T[a] @ V.T).float()
        self_sim = sims.gather(1, a[:, None])
        gt_rank1 += int((sims.max(1).values <= self_sim[:, 0]).sum())
        sims.scatter_(1, a[:, None], -1e4)
        top = sims.topk(k, dim = 1).indices
        tt = torch.einsum("ad,akd->ak", T[a].float(), T[top].float())
        vv = torch.einsum("ad,akd->ak", V[a].float(), V[top].float())
        bad_t = tt >= max_text_cos
        bad_v = vv >= max_img_cos
        n_guard_text += int(bad_t.sum())
        n_guard_img += int((bad_v & ~bad_t).sum())
        keep = ~(bad_t | bad_v)
        # stable compaction: kept candidates first, in score order
        order = torch.argsort((~keep).to(torch.int8), dim = 1, stable = True)
        cand = top.gather(1, order)[:, :pool]
        ok = keep.gather(1, order)[:, :pool]
        out[s : s + len(a)] = torch.where(ok, cand, torch.full_like(cand, -1)).cpu().numpy()
    filled = (out >= 0).sum(1)
    stats = {
        "anchors": len(anchors),
        "pool": pool,
        "frozen_gt_top1_pct": round(100.0 * gt_rank1 / max(len(anchors), 1), 2),
        "guard_text_removed": n_guard_text,
        "guard_img_removed": n_guard_img,
        "pool_filled_mean": round(float(filled.mean()), 2) if len(filled) else 0.0,
        "pool_filled_min": int(filled.min()) if len(filled) else 0,
    }
    return out, stats


def load_cf_twins(parquet_path: str | Path) -> dict[str, list[str]]:
    """``{image_id -> [twin ids]}`` from ``counterfactual_index_merged.parquet`` (given twin first)."""
    import pyarrow.parquet as pq

    table = pq.read_table(Path(parquet_path), columns = ["image_id", "cf_image_ids"])
    return {str(r["image_id"]): [str(x) for x in (r["cf_image_ids"] or [])] for r in table.to_pylist()}


# ----------------------------------------------------------------------------- groups


class GroupDataset(torch.utils.data.Dataset):
    """One item = one caption with its positive image and ``group_size - 1`` negatives (positive first)."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        anchors: Sequence[int],
        hard_pool: np.ndarray,
        store: ImageStore,
        group_size: int = 8,
        hard_top: int = 32,
        cf_twins: Mapping[str, Sequence[str]] | None = None,
        cf_prob: float = 0.5,
        n_random: int = 1,
        max_side: int = 384,
        aug_prob: float = 0.5,
        seed: int = 0,
        fixed: bool = False,
    ) -> None:
        if group_size < 2:
            raise ValueError("group_size must be >= 2")
        self.rows = rows
        self.anchors = list(anchors)
        self.hard_pool = hard_pool
        self.store = store
        self.group_size = group_size
        self.hard_top = hard_top
        self.cf_twins = cf_twins or {}
        self.cf_prob = cf_prob
        self.n_random = n_random
        self.max_side = max_side
        self.aug_prob = aug_prob
        self.seed = seed
        # fixed=True: the same negatives and no augmentation on every call (validation groups)
        self.fixed = fixed
        self.id_to_row = {str(r["image_id"]): i for i, r in enumerate(rows)}
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.anchors)

    def negatives(self, i: int, rng: random.Random) -> list[int]:
        """Row indices of the negatives for item ``i``."""
        a = self.anchors[i]
        need = self.group_size - 1
        chosen: list[int] = []
        twins = [self.id_to_row[t] for t in self.cf_twins.get(str(self.rows[a]["image_id"]), [])
                 if t in self.id_to_row and self.id_to_row[t] != a]
        if twins and rng.random() < self.cf_prob:
            # the given (dataset) twin is stored first; prefer it half of the time
            chosen.append(twins[0] if rng.random() < 0.5 else rng.choice(twins))
        hard = [int(x) for x in self.hard_pool[i][: self.hard_top] if x >= 0 and int(x) not in chosen]
        n_hard = max(0, need - len(chosen) - self.n_random)
        chosen += rng.sample(hard, min(n_hard, len(hard)))
        while len(chosen) < need:
            r = rng.randrange(len(self.rows))
            if r != a and r not in chosen:
                chosen.append(r)
        return chosen[:need]

    def __getitem__(self, i: int) -> dict[str, Any]:
        seed = self.seed * 1_000_003 + i if self.fixed else self.seed * 1_000_003 + i + 7919 * (self.epoch + 1)
        rng = random.Random(seed)
        a = self.anchors[i]
        rows = [a] + self.negatives(i, rng)
        images = []
        for r in rows:
            im = self.store.get(str(self.rows[r]["image_id"]))
            if not self.fixed and rng.random() < self.aug_prob:
                im = cctv_degrade(im, rng)
            images.append(resize_for_qwen3(im, max_side = self.max_side))
        return {"caption": self.rows[a]["caption"], "images": images,
                "ids": [str(self.rows[r]["image_id"]) for r in rows]}


def build_messages(caption: str, image: Image.Image, instruct: str) -> list[dict[str, Any]]:
    """The M3 pointwise prompt (same text as ``QwenVLReranker.build_messages``)."""
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "text", "text": "<Instruct>: " + instruct},
            {"type": "text", "text": "<Query>:"},
            {"type": "text", "text": caption},
            {"type": "text", "text": "\n<Document>:"},
            {"type": "image", "image": image},
        ]},
    ]


class GroupCollator:
    """Tokenize a list of groups into one left-padded batch of ``B * G`` pointwise prompts."""

    def __init__(self, processor: Any, instruct: str = DEFAULT_RERANK_INSTRUCT) -> None:
        self.processor = processor
        self.instruct = instruct

    def __call__(self, groups: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        sizes = {len(g["images"]) for g in groups}
        if len(sizes) != 1:
            raise ValueError(f"groups of different sizes in one batch: {sizes}")
        msgs = [build_messages(g["caption"], im, self.instruct) for g in groups for im in g["images"]]
        inputs = chat_inputs(self.processor, msgs)
        return {"inputs": dict(inputs), "n_groups": len(groups), "group_size": sizes.pop(),
                "ids": [g["ids"] for g in groups]}


# ----------------------------------------------------------------------------- model and loss


def yes_no_direction(lm: Any, processor: Any) -> torch.Tensor:
    """``w_yes - w_no`` from the LM head (fp32, detached)."""
    vocab = processor.tokenizer.get_vocab()
    head = lm.get_output_embeddings().weight
    return (head[vocab["yes"]] - head[vocab["no"]]).detach().float().clone()


def load_for_training(
    model_id: str = DEFAULT_RERANKER_MODEL_ID,
    device: str | torch.device = "cuda",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_vision: bool = False,
    grad_ckpt: bool = False,
) -> tuple[Any, Any, torch.Tensor]:
    """Base reranker in bf16 with LoRA on the language model (and optionally the vision tower).

    Returns ``(peft_model, processor, w_diff)``; LoRA weights are kept in fp32.
    """
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_id, padding_side = "left")
    lm = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype = torch.bfloat16).to(device)
    w_diff = yes_no_direction(lm, processor).to(device)
    lm.config.use_cache = False
    if grad_ckpt:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    target = LORA_TEXT_TARGETS if not lora_vision else f"({LORA_TEXT_TARGETS})|({LORA_VISION_TARGETS})"
    cfg = LoraConfig(r = lora_r, lora_alpha = lora_alpha, lora_dropout = lora_dropout,
                     target_modules = target, bias = "none")
    model = get_peft_model(lm, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model, processor, w_diff


def inner_vl_model(model: Any) -> Any:
    """The ``Qwen3VLModel`` (vision + language, no LM head) inside a PEFT or plain wrapper."""
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    return m.model


def pair_logits(model: Any, inputs: Mapping[str, torch.Tensor], w_diff: torch.Tensor) -> torch.Tensor:
    """``yes_logit - no_logit`` at the last (generation) position for every prompt in the batch."""
    with torch.autocast("cuda", dtype = torch.bfloat16, enabled = w_diff.is_cuda):
        hidden = inner_vl_model(model)(**inputs, use_cache = False).last_hidden_state[:, -1]
    return hidden.float() @ w_diff


def group_loss(logits: torch.Tensor, n_groups: int, group_size: int, tau: float = 1.0,
               bce_weight: float = 0.0) -> tuple[torch.Tensor, dict[str, float]]:
    """Listwise softmax CE (positive at index 0 of every group) + optional pointwise BCE."""
    g = logits.view(n_groups, group_size)
    target = torch.zeros(n_groups, dtype = torch.long, device = g.device)
    ce = torch.nn.functional.cross_entropy(g / tau, target)
    loss = ce
    bce = torch.zeros((), device = g.device)
    if bce_weight > 0:
        labels = torch.zeros_like(g)
        labels[:, 0] = 1.0
        bce = torch.nn.functional.binary_cross_entropy_with_logits(g, labels)
        loss = loss + bce_weight * bce
    with torch.no_grad():
        acc = (g.argmax(1) == 0).float().mean()
        margin = (g[:, 0] - g[:, 1:].max(1).values).mean()
    return loss, {"loss": float(loss.detach()), "ce": float(ce.detach()), "bce": float(bce.detach()),
                  "acc": float(acc), "margin": float(margin)}


@torch.no_grad()
def group_metrics(all_logits: Sequence[np.ndarray]) -> dict[str, float]:
    """Accuracy (positive ranked first) and MRR of the positive inside each group."""
    if not all_logits:
        return {"acc": 0.0, "mrr": 0.0, "n": 0}
    g = np.stack(all_logits)
    rank = 1 + (g[:, 1:] > g[:, :1]).sum(1)
    return {"acc": round(100.0 * float(np.mean(rank == 1)), 2), "mrr": round(100.0 * float(np.mean(1.0 / rank)), 2),
            "n": int(len(g))}


# ----------------------------------------------------------------------------- export and loading


def copy_processor_files(model_id: str, out_dir: str | Path) -> None:
    """Copy tokenizer / processor / chat-template files of the base snapshot next to merged weights."""
    from huggingface_hub import snapshot_download

    src = Path(model_id) if Path(model_id).is_dir() else Path(snapshot_download(model_id))
    out = Path(out_dir)
    skip = {"model.safetensors", "config.json", "generation_config.json", "model.safetensors.index.json"}
    for p in src.iterdir():
        if p.name in skip or p.name.startswith("model-") or p.name.endswith(".md"):
            continue
        dst = out / p.name
        if p.is_dir():
            shutil.copytree(p, dst, dirs_exist_ok = True)
        else:
            shutil.copy2(p, dst)


def save_merged(model: Any, model_id: str, out_dir: str | Path) -> Path:
    """Merge LoRA into the base weights and save a full model directory loadable by ``QwenVLReranker``."""
    out = Path(out_dir)
    out.mkdir(parents = True, exist_ok = True)
    merged = model.merge_and_unload()
    for p in merged.parameters():
        p.data = p.data.to(torch.bfloat16)
    merged.config.use_cache = True
    merged.save_pretrained(out, safe_serialization = True)
    copy_processor_files(model_id, out)
    return out


def load_reranker(
    path: str,
    base_model_id: str = DEFAULT_RERANKER_MODEL_ID,
    device: str = "cuda",
    max_side: int = 384,
    instruct: str = DEFAULT_RERANK_INSTRUCT,
) -> QwenVLReranker:
    """A loaded ``QwenVLReranker`` from a hub id, a merged model directory or a LoRA adapter directory."""
    if not (Path(path) / "adapter_config.json").exists():
        rr = QwenVLReranker(model_id = path, device = device, dtype = "bfloat16", max_side = max_side, instruct = instruct)
        rr.load()
        return rr
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(base_model_id, padding_side = "left")
    lm = Qwen3VLForConditionalGeneration.from_pretrained(base_model_id, dtype = torch.bfloat16).to(device)
    lm = PeftModel.from_pretrained(lm, path).merge_and_unload().eval()
    vocab = processor.tokenizer.get_vocab()
    head = lm.get_output_embeddings().weight
    return QwenVLReranker(model_id = path, device = device, dtype = "bfloat16", max_side = max_side, instruct = instruct,
                          processor = processor, backbone = lm.model, w_yes = head[vocab["yes"]].detach(),
                          w_no = head[vocab["no"]].detach())


def cosine_lr(step: int, total: int, warmup: int) -> float:
    """Linear warmup then cosine decay to 0, as a multiplier of the base learning rate."""
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
