"""Losses for WiSE-Ortho-DoRA: appearance InfoNCE, action counterfactual margin/contrast, and KL distillation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def appearance_infonce_loss(
    img_app: torch.Tensor,
    txt_app: torch.Tensor,
    logit_scale: torch.Tensor | float,
    cf_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric in-batch InfoNCE in appearance space, masking mined counterfactual pairs.

    Args:
        img_app: Image appearance embeddings of shape ``(N_img, D)``, where the first
            ``B = txt_app.shape[0]`` rows are positive anchors and optional remaining rows
            are in-batch mined counterfactual images.
        txt_app: Text appearance embeddings of shape ``(B, D)``.
        logit_scale: Positive multiplicative logit scale (e.g. ``model.logit_scale.exp()``).
        cf_mask: Optional boolean mask of shape ``(B, N_img)`` or ``(B, B)`` marking mined
            visual counterfactual pairs ``(i, j)`` that must NOT be penalized as negatives
            in appearance space. Diagonal positives ``(i, i)`` are always preserved.
    """
    if img_app.ndim != 2 or txt_app.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got img={img_app.shape}, txt={txt_app.shape}.")
    bsz = txt_app.shape[0]
    n_img = img_app.shape[0]
    if n_img < bsz:
        raise ValueError(f"Expected N_img >= B, got N_img={n_img} < B={bsz}.")
    if bsz == 0:
        raise ValueError("Batch size must be positive.")

    img_u = F.normalize(img_app.float(), dim=-1, eps=1e-6)
    txt_u = F.normalize(txt_app.float(), dim=-1, eps=1e-6)
    scale = torch.as_tensor(logit_scale, dtype=torch.float32, device=txt_u.device).clamp(1e-4, 100.0)

    logits_t2i = scale * (txt_u @ img_u.T)  # (B, N_img)
    logits_i2t = scale * (img_u[:bsz] @ txt_u.T)  # (B, B)

    labels = torch.arange(bsz, device=txt_u.device, dtype=torch.long)
    eye_b = torch.eye(bsz, dtype=torch.bool, device=txt_u.device)

    if cf_mask is not None:
        mask = cf_mask.to(dtype=torch.bool, device=txt_u.device)
        if mask.shape == (bsz, n_img):
            pos_t2i = F.one_hot(labels, num_classes=n_img).to(dtype=torch.bool)
            logits_t2i = logits_t2i.masked_fill(mask & ~pos_t2i, -1e9)
            mask_i2t = mask[:, :bsz].T & ~eye_b
            logits_i2t = logits_i2t.masked_fill(mask_i2t, -1e9)
        elif mask.shape == (bsz, bsz):
            mask_bb = mask & ~eye_b
            if n_img == bsz:
                logits_t2i = logits_t2i.masked_fill(mask_bb, -1e9)
            else:
                padded = torch.zeros((bsz, n_img), dtype=torch.bool, device=txt_u.device)
                padded[:, :bsz] = mask_bb
                logits_t2i = logits_t2i.masked_fill(padded, -1e9)
            logits_i2t = logits_i2t.masked_fill(mask_bb.T, -1e9)
        else:
            raise ValueError(
                f"cf_mask shape {tuple(mask.shape)} must match ({bsz}, {n_img}) or ({bsz}, {bsz})."
            )

    loss_t2i = F.cross_entropy(logits_t2i, labels)
    loss_i2t = F.cross_entropy(logits_i2t, labels)
    return 0.5 * (loss_t2i + loss_i2t)


def action_counterfactual_loss(
    img_act: torch.Tensor,
    txt_act: torch.Tensor,
    cf_img_act: torch.Tensor,
    margin: float = 0.25,
    temp: float = 0.07,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Contrastive + hinge margin loss separating ``(txt_act, img_act)`` from ``(txt_act, cf_img_act)``.

    Args:
        img_act: Anchor image action embeddings ``(B, D)``.
        txt_act: Anchor text action embeddings ``(B, D)``.
        cf_img_act: Mined counterfactual image action embeddings ``(B, D)`` or ``(B, K, D)``.
        margin: Hinge margin separating positive similarity from counterfactual similarity.
        temp: Softmax temperature for contrastive separation.
        valid_mask: Optional boolean mask ``(B,)`` indicating which anchors have a valid counterfactual.
    """
    if temp <= 0:
        raise ValueError(f"temp must be positive, got {temp}.")
    if img_act.ndim != 2 or txt_act.ndim != 2 or img_act.shape != txt_act.shape:
        raise ValueError(f"Expected matching 2D (B, D) tensors, got img={img_act.shape}, txt={txt_act.shape}.")
    bsz = txt_act.shape[0]
    if bsz == 0:
        raise ValueError("Batch size must be positive.")

    img_u = F.normalize(img_act.float(), dim=-1, eps=1e-6)
    txt_u = F.normalize(txt_act.float(), dim=-1, eps=1e-6)
    cf_u = F.normalize(cf_img_act.float(), dim=-1, eps=1e-6)

    pos_sim = (txt_u * img_u).sum(dim=-1)  # (B,)
    inbatch_sims = txt_u @ img_u.T  # (B, B)
    labels = torch.arange(bsz, device=txt_u.device, dtype=torch.long)

    if cf_u.ndim == 2:
        if cf_u.shape != txt_u.shape:
            raise ValueError(f"Expected cf_img_act shape {tuple(txt_u.shape)}, got {tuple(cf_u.shape)}.")
        cf_sim = (txt_u * cf_u).sum(dim=-1)  # (B,)
        hinge = F.relu(float(margin) - (pos_sim - cf_sim))
        logits = torch.cat([inbatch_sims, cf_sim.unsqueeze(-1)], dim=-1) / float(temp)
    elif cf_u.ndim == 3:
        if cf_u.shape[0] != bsz or cf_u.shape[2] != txt_u.shape[1]:
            raise ValueError(
                f"Expected cf_img_act shape ({bsz}, K, {txt_u.shape[1]}), got {tuple(cf_u.shape)}."
            )
        cf_sim = torch.einsum("bd,bkd->bk", txt_u, cf_u)
        hinge = F.relu(float(margin) - (pos_sim.unsqueeze(-1) - cf_sim)).mean(dim=-1)
        logits = torch.cat([inbatch_sims, cf_sim], dim=-1) / float(temp)
    else:
        raise ValueError(f"Expected 2D or 3D cf_img_act, got shape {tuple(cf_u.shape)}.")

    contrastive = F.cross_entropy(logits, labels, reduction="none")
    per_sample = contrastive + hinge

    if valid_mask is not None:
        vm = valid_mask.to(dtype=torch.bool, device=per_sample.device)
        if not torch.any(vm):
            return per_sample.sum() * 0.0
        return per_sample[vm].mean()

    return per_sample.mean()


def kl_distillation_loss(
    student_sims: torch.Tensor,
    teacher_sims: torch.Tensor,
    temp: float = 0.07,
) -> torch.Tensor:
    """Symmetric row/col KL divergence ``KL(p_student || p_teacher)`` against cached frozen logits."""
    if temp <= 0:
        raise ValueError(f"temp must be positive, got {temp}.")
    if student_sims.ndim != 2 or student_sims.shape != teacher_sims.shape:
        raise ValueError(
            f"Expected matching 2D similarity matrices, got {student_sims.shape} vs {teacher_sims.shape}."
        )
    if student_sims.shape[0] == 0 or student_sims.shape[1] == 0:
        raise ValueError(f"Similarity matrices must be non-empty, got {student_sims.shape}.")

    s_logits = student_sims.float() / float(temp)
    t_logits = teacher_sims.float().detach() / float(temp)

    # Row-wise KL(p_student || p_teacher)
    log_ps_row = F.log_softmax(s_logits, dim=-1)
    ps_row = log_ps_row.exp()
    log_pt_row = F.log_softmax(t_logits, dim=-1)
    kl_row = (ps_row * (log_ps_row - log_pt_row)).sum(dim=-1).mean()

    # Column-wise KL(p_student || p_teacher)
    log_ps_col = F.log_softmax(s_logits, dim=-2)
    ps_col = log_ps_col.exp()
    log_pt_col = F.log_softmax(t_logits, dim=-2)
    kl_col = (ps_col * (log_ps_col - log_pt_col)).sum(dim=-2).mean()

    return 0.5 * (kl_row + kl_col)


class WiSEOrthoLoss(nn.Module):
    """Combined loss: ``L_app + lambda1 * L_act + lambda2 * L_KL``."""

    def __init__(
        self,
        lambda1: float = 0.5,
        lambda2: float = 0.5,
        margin: float = 0.25,
        temp: float = 0.07,
    ) -> None:
        super().__init__()
        self.lambda1 = float(lambda1)
        self.lambda2 = float(lambda2)
        self.margin = float(margin)
        self.temp = float(temp)

    def forward(
        self,
        img_app: torch.Tensor,
        txt_app: torch.Tensor,
        img_act: torch.Tensor,
        txt_act: torch.Tensor,
        student_sims: torch.Tensor,
        teacher_sims: torch.Tensor,
        logit_scale: torch.Tensor | float,
        cf_img_app: torch.Tensor | None = None,
        cf_img_act: torch.Tensor | None = None,
        cf_mask: torch.Tensor | None = None,
        cf_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total WiSE-Ortho loss and scalar metrics dictionary."""
        bsz = txt_app.shape[0]
        if cf_img_app is not None:
            all_img_app = torch.cat([img_app, cf_img_app], dim=0)
            if cf_mask is None:
                auto_mask = torch.zeros((bsz, 2 * bsz), dtype=torch.bool, device=txt_app.device)
                idx = torch.arange(bsz, device=txt_app.device)
                if cf_valid_mask is not None:
                    vm = cf_valid_mask.to(dtype=torch.bool, device=txt_app.device)
                    auto_mask[idx[vm], bsz + idx[vm]] = True
                    # Anchors without a counterfactual carry zero-image placeholders: hide those
                    # columns from every query so they never act as InfoNCE negatives.
                    auto_mask[:, bsz + idx[~vm]] = True
                else:
                    auto_mask[idx, bsz + idx] = True
                used_cf_mask: torch.Tensor | None = auto_mask
            else:
                used_cf_mask = cf_mask
        else:
            all_img_app = img_app
            used_cf_mask = cf_mask

        l_app = appearance_infonce_loss(
            all_img_app,
            txt_app,
            logit_scale=logit_scale,
            cf_mask=used_cf_mask,
        )

        if cf_img_act is not None and self.lambda1 > 0.0:
            l_act = action_counterfactual_loss(
                img_act,
                txt_act,
                cf_img_act,
                margin=self.margin,
                temp=self.temp,
                valid_mask=cf_valid_mask,
            )
        else:
            l_act = torch.zeros((), dtype=torch.float32, device=txt_app.device)

        if self.lambda2 > 0.0:
            l_kl = kl_distillation_loss(student_sims, teacher_sims, temp=self.temp)
        else:
            l_kl = torch.zeros((), dtype=torch.float32, device=txt_app.device)

        total = l_app + self.lambda1 * l_act + self.lambda2 * l_kl
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_app": float(l_app.detach().item()),
            "loss_act": float(l_act.detach().item()),
            "loss_kl": float(l_kl.detach().item()),
        }
        return total, metrics
