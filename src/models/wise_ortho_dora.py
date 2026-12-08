"""WiSE-Ortho-DoRA model: DoRA backbone adaptation + orthogonal appearance/action subspaces."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.siglip2_wrapper import (
    DEFAULT_ATTN_PROJS,
    build_top_k_target_modules,
    extract_pooler_output,
    get_backbone_dims,
    unwrap_backbone,
)

ModelMode = Literal["wise_ortho_dora", "vanilla_dora"]


def gram_schmidt_orthogonalize(
    z_act: torch.Tensor,
    z_app: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Project out ``z_app`` from ``z_act`` and L2-normalize so ``<z_app, z_act_tilde> == 0``.

    Performs iterated Gram-Schmidt in FP32 for numerical exactness and falls back
    deterministically to the least-aligned coordinate basis orthogonalized against
    ``z_app`` when ``z_act`` and ``z_app`` are collinear (or near-zero).
    """
    z_act_f = z_act.float()
    z_app_f = z_app.float()

    app_norm = z_app_f.norm(dim=-1, keepdim=True)
    u_app = z_app_f / app_norm.clamp_min(eps)

    # Iterated Gram-Schmidt (2 passes) eliminates FP32 cancellation drift.
    res = z_act_f - (z_act_f * u_app).sum(dim=-1, keepdim=True) * u_app
    res = res - (res * u_app).sum(dim=-1, keepdim=True) * u_app

    act_norm = z_act_f.norm(dim=-1, keepdim=True)
    res_norm = res.norm(dim=-1, keepdim=True)
    collinear_mask = res_norm <= (1e-5 * act_norm.clamp_min(1.0))

    if torch.any(collinear_mask):
        # Deterministic orthogonal fallback: pick coordinate axis with smallest |u_app_k|.
        min_idx = u_app.abs().argmin(dim=-1, keepdim=True)
        e_k = torch.zeros_like(u_app).scatter_(-1, min_idx, 1.0)
        fb = e_k - u_app.gather(-1, min_idx) * u_app
        fb = fb - (fb * u_app).sum(dim=-1, keepdim=True) * u_app
        fb_unit = fb / fb.norm(dim=-1, keepdim=True).clamp_min(eps)
        normal_unit = res / res_norm.clamp_min(eps)
        out = torch.where(collinear_mask, fb_unit, normal_unit)
    else:
        out = res / res_norm.clamp_min(eps)

    # Guard degenerate all-zero z_app case where u_app is zero and out should still be unit norm.
    zero_app = app_norm < eps
    if torch.any(zero_app):
        fallback_act = z_act_f / act_norm.clamp_min(eps)
        out = torch.where(zero_app, fallback_act, out)
        # If both z_act and z_app are zero, return e_0 unit vector.
        both_zero = zero_app & (act_norm < eps)
        if torch.any(both_zero):
            e_0 = torch.zeros_like(out)
            e_0[..., 0] = 1.0
            out = torch.where(both_zero, e_0, out)

    return out


def compose_wise_embedding(
    v0: torch.Tensor,
    z_app: torch.Tensor,
    z_act_tilde: torch.Tensor,
    beta: float | torch.Tensor = 0.5,
    alpha: float | torch.Tensor = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compose single-vector WiSE-Ortho embedding:
    ``e = [sqrt(1-beta)*v0, sqrt(beta*(1-alpha))*z_app, sqrt(beta*alpha)*z_act_tilde]``.
    """
    v0_u = F.normalize(v0.float(), dim=-1, eps=eps)
    z_app_u = F.normalize(z_app.float(), dim=-1, eps=eps)
    z_act_u = F.normalize(z_act_tilde.float(), dim=-1, eps=eps)

    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=v0_u.device).clamp(0.0, 1.0)
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=v0_u.device).clamp(0.0, 1.0)

    while beta_t.ndim < v0_u.ndim - 1:
        beta_t = beta_t.unsqueeze(0)
    while alpha_t.ndim < v0_u.ndim - 1:
        alpha_t = alpha_t.unsqueeze(0)

    w0 = torch.sqrt((1.0 - beta_t).clamp_min(0.0)).unsqueeze(-1)
    w_app = torch.sqrt((beta_t * (1.0 - alpha_t)).clamp_min(0.0)).unsqueeze(-1)
    w_act = torch.sqrt((beta_t * alpha_t).clamp_min(0.0)).unsqueeze(-1)

    composed = torch.cat([w0 * v0_u, w_app * z_app_u, w_act * z_act_u], dim=-1)
    return F.normalize(composed, dim=-1, eps=eps)


def compute_subspace_disagreement(
    img_app: torch.Tensor | np.ndarray,
    txt_app: torch.Tensor | np.ndarray,
    img_act: torch.Tensor | np.ndarray,
    txt_act: torch.Tensor | np.ndarray,
    top_k: int = 5,
) -> torch.Tensor | np.ndarray:
    """Compute per-query Top-K Jaccard disagreement ``1 - |TopK_app ∩ TopK_act| / |TopK_app ∪ TopK_act|``."""
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    is_numpy = isinstance(txt_app, np.ndarray)
    img_app_t = F.normalize(torch.as_tensor(img_app, dtype=torch.float32), dim=-1, eps=1e-6)
    txt_app_t = F.normalize(torch.as_tensor(txt_app, dtype=torch.float32), dim=-1, eps=1e-6)
    img_act_t = F.normalize(torch.as_tensor(img_act, dtype=torch.float32), dim=-1, eps=1e-6)
    txt_act_t = F.normalize(torch.as_tensor(txt_act, dtype=torch.float32), dim=-1, eps=1e-6)

    if img_app_t.ndim != 2 or txt_app_t.ndim != 2 or img_act_t.ndim != 2 or txt_act_t.ndim != 2:
        raise ValueError("All subspace embedding inputs must be 2D tensors [N, D].")
    if img_app_t.shape != img_act_t.shape:
        raise ValueError(f"Gallery shape mismatch: {img_app_t.shape} vs {img_act_t.shape}.")
    if txt_app_t.shape != txt_act_t.shape:
        raise ValueError(f"Query shape mismatch: {txt_app_t.shape} vs {txt_act_t.shape}.")
    if img_app_t.shape[1] != txt_app_t.shape[1]:
        raise ValueError(f"Embedding dimension mismatch: {img_app_t.shape[1]} vs {txt_app_t.shape[1]}.")

    n_q = txt_app_t.shape[0]
    n_g = img_app_t.shape[0]
    if n_q == 0 or n_g == 0:
        raise ValueError(f"Inputs must be non-empty, got N_q={n_q}, N_g={n_g}.")

    k = min(top_k, n_g)
    sim_app = txt_app_t @ img_app_t.T
    sim_act = txt_act_t @ img_act_t.T

    topk_app = torch.topk(sim_app, k=k, dim=-1).indices
    topk_act = torch.topk(sim_act, k=k, dim=-1).indices

    # Vectorized set intersection: count matches between topk_app[q, :, None] and topk_act[q, None, :]
    matches = (topk_app.unsqueeze(-1) == topk_act.unsqueeze(-2)).any(dim=-1).sum(dim=-1).float()
    union = (2.0 * float(k) - matches).clamp_min(1.0)
    disagreement = 1.0 - (matches / union)

    if is_numpy:
        return disagreement.cpu().numpy().astype(np.float32)
    return disagreement


class ResidualSubspaceHead(nn.Module):
    """Lightweight zero-init residual MLP projection preserving unit L2 norm."""

    def __init__(self, dim: int = 1152, hidden_dim: int = 512, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.to(dtype=self.norm.weight.dtype)
        delta = self.fc2(self.act(self.fc1(self.norm(x_in))))
        return F.normalize((x_in + delta).float(), dim=-1, eps=self.eps)


class AlphaGate(nn.Module):
    """Text-conditioned lightweight MLP gate outputting ``alpha(T) in (0, 1)``."""

    def __init__(self, dim: int = 1152, hidden_dim: int = 128) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.to(dtype=self.norm.weight.dtype)
        logits = self.fc2(self.act(self.fc1(self.norm(x_in)))).float().squeeze(-1)
        return torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)


class WiSEOrthoDoRA(nn.Module):
    """SigLIP2 with top-k DoRA adaptation + orthogonal appearance/action subspace decomposition."""

    def __init__(
        self,
        backbone: nn.Module,
        mode: ModelMode = "wise_ortho_dora",
        dim: int | None = None,
        head_hidden_dim: int = 512,
        gate_hidden_dim: int = 128,
        beta: float = 0.5,
        n_dora_layers: int = 6,
        dora_r: int = 16,
        dora_alpha: int = 32,
        dora_dropout: float = 0.05,
        target_projs: Sequence[str] = DEFAULT_ATTN_PROJS,
        apply_dora: bool = True,
        keep_trainable_fp32: bool = False,
        logit_scale_init: float = math.log(20.0),
    ) -> None:
        super().__init__()
        if mode not in ("wise_ortho_dora", "vanilla_dora"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'wise_ortho_dora' or 'vanilla_dora'.")
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {beta}.")

        inferred_dim, n_vis, n_txt = get_backbone_dims(backbone) if dim is None else (dim, 0, 0)
        self.dim = int(inferred_dim if dim is None else dim)
        self.mode: ModelMode = mode
        self.beta = float(beta)
        self.n_dora_layers = int(n_dora_layers)
        self.dora_r = int(dora_r)
        self.dora_alpha = int(dora_alpha)
        self.dora_dropout = float(dora_dropout)
        self.target_projs = tuple(target_projs)
        self.head_hidden_dim = int(head_hidden_dim)
        self.gate_hidden_dim = int(gate_hidden_dim)
        self.keep_trainable_fp32 = bool(keep_trainable_fp32)

        is_peft = hasattr(backbone, "peft_config")
        if is_peft:
            self.backbone = backbone
            self.target_modules: list[str] = []
        else:
            for param in backbone.parameters():
                param.requires_grad = False
            self.target_modules = build_top_k_target_modules(
                backbone,
                n_dora_layers=self.n_dora_layers,
                proj_names=self.target_projs,
            )
            if apply_dora and self.n_dora_layers > 0:
                if not self.target_modules:
                    raise ValueError(
                        "No target attention projection modules found on backbone "
                        f"(n_vis={n_vis}, n_txt={n_txt}, target_projs={self.target_projs})."
                    )
                from peft import LoraConfig, get_peft_model

                lora_cfg = LoraConfig(
                    r=self.dora_r,
                    lora_alpha=self.dora_alpha,
                    lora_dropout=self.dora_dropout,
                    bias="none",
                    use_dora=True,
                    target_modules=self.target_modules,
                )
                self.backbone = get_peft_model(backbone, lora_cfg)
            else:
                self.backbone = backbone

        if self.mode == "wise_ortho_dora":
            self.head_app: ResidualSubspaceHead | None = ResidualSubspaceHead(
                dim=self.dim, hidden_dim=self.head_hidden_dim
            )
            self.head_act: ResidualSubspaceHead | None = ResidualSubspaceHead(
                dim=self.dim, hidden_dim=self.head_hidden_dim
            )
            self.alpha_gate: AlphaGate | None = AlphaGate(
                dim=self.dim, hidden_dim=self.gate_hidden_dim
            )
        else:
            self.head_app = None
            self.head_act = None
            self.alpha_gate = None

        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale_init), dtype=torch.float32))

        if self.keep_trainable_fp32:
            self.cast_trainable_to_fp32()

    def cast_trainable_to_fp32(self) -> None:
        """Keep frozen base weights in FP16/BF16 while keeping trainable params in FP32 for GradScaler."""
        for param in self.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()

    def get_config(self) -> dict[str, Any]:
        """Return serializable model architecture configuration."""
        return {
            "mode": self.mode,
            "dim": self.dim,
            "head_hidden_dim": self.head_hidden_dim,
            "gate_hidden_dim": self.gate_hidden_dim,
            "beta": self.beta,
            "n_dora_layers": self.n_dora_layers,
            "dora_r": self.dora_r,
            "dora_alpha": self.dora_alpha,
            "dora_dropout": self.dora_dropout,
            "target_projs": list(self.target_projs),
            "keep_trainable_fp32": self.keep_trainable_fp32,
        }

    def encode_images(
        self,
        pixel_values: torch.Tensor,
        v0: torch.Tensor | None = None,
        beta: float | None = None,
        alpha: float | torch.Tensor = 0.5,
    ) -> dict[str, torch.Tensor]:
        """Encode images into backbone features and (for ``wise_ortho_dora``) orthogonal subspaces."""
        base = unwrap_backbone(self.backbone)
        raw = extract_pooler_output(base.get_image_features(pixel_values=pixel_values))
        raw_norm = F.normalize(raw.float(), dim=-1, eps=1e-6)

        if self.mode == "vanilla_dora":
            return {"raw": raw_norm, "emb": raw_norm}

        assert self.head_app is not None and self.head_act is not None
        z_app = self.head_app(raw)
        z_act_raw = self.head_act(raw)
        z_act = gram_schmidt_orthogonalize(z_act_raw, z_app)

        out: dict[str, torch.Tensor] = {
            "raw": raw_norm,
            "z_app": z_app,
            "z_act": z_act,
        }
        anchor = raw_norm if v0 is None else v0
        out["emb"] = self.compose_wise_embedding(
            anchor, z_app, z_act, beta=self.beta if beta is None else beta, alpha=alpha
        )
        return out

    def encode_texts(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        t0: torch.Tensor | None = None,
        beta: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode texts into backbone features and (for ``wise_ortho_dora``) orthogonal subspaces + gate."""
        base = unwrap_backbone(self.backbone)
        kwargs: dict[str, Any] = {"input_ids": input_ids}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        raw = extract_pooler_output(base.get_text_features(**kwargs))
        raw_norm = F.normalize(raw.float(), dim=-1, eps=1e-6)

        if self.mode == "vanilla_dora":
            return {"raw": raw_norm, "emb": raw_norm}

        assert self.head_app is not None and self.head_act is not None and self.alpha_gate is not None
        z_app = self.head_app(raw)
        z_act_raw = self.head_act(raw)
        z_act = gram_schmidt_orthogonalize(z_act_raw, z_app)
        alpha = self.alpha_gate(raw)

        anchor = raw_norm if t0 is None else t0
        emb = self.compose_wise_embedding(
            anchor, z_app, z_act, beta=self.beta if beta is None else beta, alpha=alpha
        )
        return {
            "raw": raw_norm,
            "z_app": z_app,
            "z_act": z_act,
            "alpha": alpha,
            "emb": emb,
        }

    def compose_wise_embedding(
        self,
        v0: torch.Tensor,
        z_app: torch.Tensor,
        z_act_tilde: torch.Tensor,
        beta: float | torch.Tensor | None = None,
        alpha: float | torch.Tensor = 0.5,
    ) -> torch.Tensor:
        """Build single-vector WiSE-Ortho embedding supporting zero-retraining ``beta`` sweeps."""
        use_beta = self.beta if beta is None else beta
        return compose_wise_embedding(v0, z_app, z_act_tilde, beta=use_beta, alpha=alpha)

    @staticmethod
    def compute_subspace_disagreement(
        img_app: torch.Tensor | np.ndarray,
        txt_app: torch.Tensor | np.ndarray,
        img_act: torch.Tensor | np.ndarray,
        txt_act: torch.Tensor | np.ndarray,
        top_k: int = 5,
    ) -> torch.Tensor | np.ndarray:
        """Return per-query Top-K Jaccard disagreement for Phase 3 routing."""
        return compute_subspace_disagreement(img_app, txt_app, img_act, txt_act, top_k=top_k)

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
        t0: torch.Tensor | None = None,
        beta: float | None = None,
    ) -> dict[str, Any]:
        """Run image and/or text encoding and return structured outputs with ``logit_scale``."""
        if pixel_values is None and input_ids is None:
            raise ValueError("At least one of `pixel_values` or `input_ids` must be provided.")

        result: dict[str, Any] = {
            "logit_scale": self.logit_scale.exp().clamp(max=100.0),
        }
        txt_out: dict[str, torch.Tensor] | None = None
        if input_ids is not None:
            txt_out = self.encode_texts(input_ids, attention_mask=attention_mask, t0=t0, beta=beta)
            result["text"] = txt_out

        if pixel_values is not None:
            alpha_for_img: float | torch.Tensor = (
                txt_out["alpha"].detach()
                if (txt_out is not None and "alpha" in txt_out and txt_out["alpha"].shape[0] == pixel_values.shape[0])
                else 0.5
            )
            result["image"] = self.encode_images(
                pixel_values, v0=v0, beta=beta, alpha=alpha_for_img
            )

        return result

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract only trainable weights (DoRA adapters, subspace heads, gate, logit_scale)."""
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        full_state = self.state_dict()
        return {k: v.detach().cpu() for k, v in full_state.items() if k in trainable_names}

    def save_checkpoint(
        self,
        path: str | Path,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        epoch: int = 0,
        global_step: int = 0,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Save trainable DoRA/head weights, config, and optional optimizer/scheduler/RNG state."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        rng_state: dict[str, Any] = {
            "torch": torch.get_rng_state(),
            "python": random.getstate(),
            "numpy": np.random.get_state(),
        }
        if torch.cuda.is_available():
            rng_state["cuda"] = torch.cuda.get_rng_state_all()

        payload: dict[str, Any] = {
            "config": self.get_config(),
            "trainable_state_dict": self.trainable_state_dict(),
            "epoch": int(epoch),
            "global_step": int(global_step),
            "rng_state": rng_state,
            "extra": extra or {},
        }
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None:
            payload["scheduler_state_dict"] = scheduler.state_dict()
        if scaler is not None:
            payload["scaler_state_dict"] = scaler.state_dict()

        torch.save(payload, out_path)
        return out_path

    def load_checkpoint(
        self,
        path: str | Path,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        map_location: str | torch.device = "cpu",
        restore_rng: bool = False,
    ) -> dict[str, Any]:
        """Restore trainable weights and optional optimizer/scheduler/scaler/RNG state into ``self``."""
        payload = torch.load(Path(path), map_location=map_location, weights_only=False)
        saved_cfg = payload.get("config", {})
        if saved_cfg.get("mode") and saved_cfg["mode"] != self.mode:
            raise ValueError(
                f"Checkpoint mode {saved_cfg['mode']!r} does not match model mode {self.mode!r}."
            )

        state = payload["trainable_state_dict"]
        incompatible = self.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in checkpoint: {incompatible.unexpected_keys}")

        if optimizer is not None and "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in payload:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if scaler is not None and "scaler_state_dict" in payload:
            scaler.load_state_dict(payload["scaler_state_dict"])

        if restore_rng and "rng_state" in payload:
            rng = payload["rng_state"]
            if "torch" in rng:
                torch.set_rng_state(rng["torch"].cpu())
            if "python" in rng:
                random.setstate(rng["python"])
            if "numpy" in rng:
                np.random.set_state(rng["numpy"])
            if torch.cuda.is_available() and "cuda" in rng:
                torch.cuda.set_rng_state_all([t.cpu() for t in rng["cuda"]])

        return {
            "epoch": int(payload.get("epoch", 0)),
            "global_step": int(payload.get("global_step", 0)),
            "config": saved_cfg,
            "extra": payload.get("extra", {}),
        }
