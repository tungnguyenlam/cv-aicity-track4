"""SigLIP2-SO400M-384 backbone wrapper and top-K DoRA layer targeting helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_SIGLIP2_MODEL_ID = "google/siglip2-so400m-patch14-384"
DEFAULT_ATTN_PROJS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")


def resolve_torch_dtype(dtype: str | torch.dtype) -> torch.dtype:
    """Convert a string precision name or ``torch.dtype`` to a canonical ``torch.dtype``."""
    if isinstance(dtype, torch.dtype):
        return dtype
    key = dtype.strip().lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "float": torch.float32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(mapping)}.")
    return mapping[key]


def unwrap_backbone(model: nn.Module) -> nn.Module:
    """Return the underlying base model if ``model`` is wrapped with PEFT."""
    base_model = getattr(model, "base_model", None)
    if base_model is not None and hasattr(base_model, "model"):
        return base_model.model  # type: ignore[return-value]
    return model


def extract_pooler_output(output: Any) -> torch.Tensor:
    """Extract tensor features from either raw tensors or Hugging Face model outputs."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0]
    raise TypeError(f"Cannot extract feature tensor from backbone output of type {type(output)}.")


def get_backbone_dims(model: nn.Module) -> tuple[int, int, int]:
    """Infer ``(hidden_dim, num_vision_layers, num_text_layers)`` from a SigLIP2/mock backbone."""
    base = unwrap_backbone(model)
    cfg = getattr(base, "config", None)

    dim: int | None = None
    n_vis: int | None = None
    n_txt: int | None = None

    if cfg is not None:
        vis_cfg = getattr(cfg, "vision_config", None)
        txt_cfg = getattr(cfg, "text_config", None)
        if vis_cfg is not None:
            dim = getattr(vis_cfg, "hidden_size", dim)
            n_vis = getattr(vis_cfg, "num_hidden_layers", n_vis)
        if txt_cfg is not None:
            if dim is None:
                dim = getattr(txt_cfg, "projection_size", None) or getattr(txt_cfg, "hidden_size", None)
            n_txt = getattr(txt_cfg, "num_hidden_layers", n_txt)
        if dim is None:
            dim = getattr(cfg, "hidden_size", None)

    if n_vis is None and hasattr(base, "vision_model"):
        enc = getattr(base.vision_model, "encoder", None)
        if enc is not None and hasattr(enc, "layers"):
            n_vis = len(enc.layers)
    if n_txt is None and hasattr(base, "text_model"):
        enc = getattr(base.text_model, "encoder", None)
        if enc is not None and hasattr(enc, "layers"):
            n_txt = len(enc.layers)

    if dim is None:
        raise ValueError("Unable to infer embedding dimension from backbone; pass `dim` explicitly.")
    return int(dim), int(n_vis or 0), int(n_txt or 0)


def build_top_k_target_modules(
    backbone: nn.Module,
    n_dora_layers: int = 6,
    proj_names: Sequence[str] = DEFAULT_ATTN_PROJS,
    include_vision: bool = True,
    include_text: bool = True,
) -> list[str]:
    """Build PEFT target module names for the top ``n_dora_layers`` vision & text encoder blocks."""
    if n_dora_layers < 0:
        raise ValueError(f"n_dora_layers must be >= 0, got {n_dora_layers}.")
    if n_dora_layers == 0:
        return []

    base = unwrap_backbone(backbone)
    _, n_vis, n_txt = get_backbone_dims(base)
    named_mods = dict(base.named_modules())

    targets: list[str] = []
    if include_vision and n_vis > 0:
        start_v = max(0, n_vis - n_dora_layers)
        for idx in range(start_v, n_vis):
            for proj in proj_names:
                name = f"vision_model.encoder.layers.{idx}.self_attn.{proj}"
                if name in named_mods:
                    targets.append(name)

    if include_text and n_txt > 0:
        start_t = max(0, n_txt - n_dora_layers)
        for idx in range(start_t, n_txt):
            for proj in proj_names:
                name = f"text_model.encoder.layers.{idx}.self_attn.{proj}"
                if name in named_mods:
                    targets.append(name)

    return targets


def set_gradient_checkpointing(model: nn.Module, enabled: bool) -> None:
    """Enable or disable gradient checkpointing on vision & text submodels when supported."""
    base = unwrap_backbone(model)
    for attr in ("vision_model", "text_model"):
        sub = getattr(base, attr, None)
        if sub is None:
            continue
        if enabled and hasattr(sub, "gradient_checkpointing_enable"):
            try:
                sub.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                sub.gradient_checkpointing_enable()
        elif not enabled and hasattr(sub, "gradient_checkpointing_disable"):
            sub.gradient_checkpointing_disable()


def load_siglip2_backbone(
    model_id: str = DEFAULT_SIGLIP2_MODEL_ID,
    dtype: str | torch.dtype = "bfloat16",
    device: str | torch.device | None = None,
    freeze: bool = True,
) -> tuple[nn.Module, Any, Any]:
    """Load SigLIP2 model, tokenizer, and image processor from Hugging Face."""
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    torch_dtype = resolve_torch_dtype(dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch_dtype)
    if freeze:
        for param in model.parameters():
            param.requires_grad = False
    if device is not None:
        model = model.to(device=device)
    return model, tokenizer, processor


class SigLIP2Wrapper(nn.Module):
    """Thin wrapper around SigLIP2 (or mock dual-encoder) for normalized feature extraction."""

    def __init__(self, backbone: nn.Module, eps: float = 1e-6) -> None:
        super().__init__()
        self.backbone = backbone
        self.eps = eps

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_SIGLIP2_MODEL_ID,
        dtype: str | torch.dtype = "bfloat16",
        device: str | torch.device | None = None,
        freeze: bool = True,
    ) -> tuple["SigLIP2Wrapper", Any, Any]:
        """Instantiate wrapper along with tokenizer and processor."""
        model, tokenizer, processor = load_siglip2_backbone(
            model_id=model_id,
            dtype=dtype,
            device=device,
            freeze=freeze,
        )
        return cls(model), tokenizer, processor

    @property
    def base_model_ref(self) -> nn.Module:
        """Return underlying SigLIP2 module whether PEFT-wrapped or raw."""
        return unwrap_backbone(self.backbone)

    def encode_images(self, pixel_values: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Extract image features, optionally L2-normalized in FP32."""
        base = self.base_model_ref
        feats = extract_pooler_output(base.get_image_features(pixel_values=pixel_values))
        if normalize:
            return F.normalize(feats.float(), dim=-1, eps=self.eps)
        return feats

    def encode_texts(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Extract text features, optionally L2-normalized in FP32."""
        base = self.base_model_ref
        kwargs: dict[str, Any] = {"input_ids": input_ids}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        feats = extract_pooler_output(base.get_text_features(**kwargs))
        if normalize:
            return F.normalize(feats.float(), dim=-1, eps=self.eps)
        return feats
