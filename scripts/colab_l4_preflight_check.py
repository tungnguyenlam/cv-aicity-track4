#!/usr/bin/env python3
"""
Phase 0C — Colab L4 Pre-Flight Check:
  Part 1: 1-Step WiSE-Ortho-DoRA Training VRAM & Stability Benchmark (BF16 on L4)
  Part 2: Real PAB2026 Qwen3-VL-Reranker-2B Reality Check (30 Hard Routed Queries on L4 BF16)

Outputs runs/phase0_l4_preflight/report.json (or --out path).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
import zipfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

os.environ["TOKENIZERS_PARALLELISM"] = "false"

SIGLIP2_ID = "google/siglip2-so400m-patch14-384"
RERANKER_ID = "Qwen/Qwen3-VL-Reranker-2B"
GALLERY_GDRIVE_ID = "1CIug1obwpdJXMOPdbHyxZvkXCCnps7nI"


class ResidualSubspaceHead(nn.Module):
    """Lightweight residual MLP projection head for appearance / action decoupling."""

    def __init__(self, dim: int = 1152, hidden_dim: int = 512) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class WiSEOrthoDoRAModel(nn.Module):
    """SigLIP2-SO400M with top-6 DoRA + dual orthogonal heads + text-gated WiSE-FT concat."""

    def __init__(self, peft_backbone: nn.Module, dim: int = 1152, beta: float = 0.5) -> None:
        super().__init__()
        self.backbone = peft_backbone
        self.dim = dim
        self.beta = beta
        self.head_app = ResidualSubspaceHead(dim=dim, hidden_dim=512)
        self.head_act = ResidualSubspaceHead(dim=dim, hidden_dim=512)
        self.alpha_gate = nn.Sequential(
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32))

    @staticmethod
    def _extract_pooler(out: object) -> torch.Tensor:
        return out.pooler_output if hasattr(out, "pooler_output") else out  # type: ignore[return-value]

    def encode_images(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base = self.backbone.base_model.model
        raw = self._extract_pooler(base.get_image_features(pixel_values=pixel_values))
        z_app = self.head_app(raw)
        z_act = self.head_act(raw)
        return self._gram_schmidt(z_app, z_act)

    def encode_texts(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base = self.backbone.base_model.model
        raw = self._extract_pooler(base.get_text_features(input_ids=input_ids))
        z_app = self.head_app(raw)
        z_act = self.head_act(raw)
        z_app_u, z_act_orth = self._gram_schmidt(z_app, z_act)
        alpha = torch.sigmoid(self.alpha_gate(raw).float()).squeeze(-1)  # (B,)
        return z_app_u, z_act_orth, alpha

    @staticmethod
    def _gram_schmidt(
        z_app: torch.Tensor, z_act: torch.Tensor, eps: float = 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_app_f = z_app.float()
        z_act_f = z_act.float()
        denom = (z_app_f * z_app_f).sum(dim=-1, keepdim=True) + eps
        proj = ((z_act_f * z_app_f).sum(dim=-1, keepdim=True) / denom) * z_app_f
        z_act_orth = F.normalize(z_act_f - proj, dim=-1, eps=eps)
        z_app_u = F.normalize(z_app_f, dim=-1, eps=eps)
        return z_app_u, z_act_orth

    def compose_embeddings(
        self,
        v0: torch.Tensor,
        z_app: torch.Tensor,
        z_act_orth: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        w0 = math.sqrt(1.0 - self.beta)
        w_app = torch.sqrt(self.beta * (1.0 - alpha)).unsqueeze(-1)
        w_act = torch.sqrt(self.beta * alpha).unsqueeze(-1)
        e = torch.cat([w0 * v0.float(), w_app * z_app, w_act * z_act_orth], dim=-1)
        return F.normalize(e, dim=-1, eps=1e-6)


def _set_grad_checkpointing(backbone: nn.Module, enabled: bool) -> None:
    base = backbone.base_model.model
    for sub in (base.vision_model, base.text_model):
        if enabled:
            sub.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            sub.gradient_checkpointing_disable()


def _parse_batch_sizes(raw_values: list[str]) -> list[int]:
    """Parse space- or comma-separated batch sizes into a list of positive ints."""
    out: list[int] = []
    for item in raw_values:
        for part in item.split(","):
            part = part.strip()
            if part:
                val = int(part)
                if val <= 0:
                    raise ValueError(f"Batch size must be positive, got {val}")
                out.append(val)
    if not out:
        raise ValueError("At least one batch size is required")
    return out


def run_part1_vram_benchmark(
    device: torch.device,
    dtype_str: str = "bfloat16",
    batch_sizes: list[int] | None = None,
) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    print("\n" + "=" * 70, flush=True)
    print(
        f"[PART 1] WiSE-Ortho-DoRA 1-Step Training VRAM & Stability Benchmark ({dtype_str})",
        flush=True,
    )
    print("=" * 70, flush=True)

    dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float16
    use_fp16_amp = dtype == torch.float16
    if batch_sizes is None:
        batch_sizes = [16, 32]

    tok = AutoTokenizer.from_pretrained(SIGLIP2_ID)
    base_model = AutoModel.from_pretrained(SIGLIP2_ID, torch_dtype=dtype).to(device)

    n_vis = base_model.config.vision_config.num_hidden_layers
    n_txt = base_model.config.text_config.num_hidden_layers
    dim = base_model.config.vision_config.hidden_size

    for p in base_model.parameters():
        p.requires_grad = False

    target_modules: list[str] = []
    for idx in range(n_vis - 6, n_vis):
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            target_modules.append(f"vision_model.encoder.layers.{idx}.self_attn.{proj}")
    for idx in range(n_txt - 6, n_txt):
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            target_modules.append(f"text_model.encoder.layers.{idx}.self_attn.{proj}")

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        use_dora=True,
        target_modules=target_modules,
    )
    peft_backbone = get_peft_model(base_model, lora_cfg).to(device=device)
    model = WiSEOrthoDoRAModel(peft_backbone, dim=dim, beta=0.5).to(device=device)
    if use_fp16_amp:
        # Keep frozen base weights in fp16; keep trainable DoRA/heads/gate in fp32 for GradScaler
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    else:
        # L4 bfloat16 default: keep backbone + heads in bfloat16 (logit_scale stays float32)
        peft_backbone.to(dtype=dtype)
        model.head_app.to(dtype=dtype)
        model.head_act.to(dtype=dtype)
        model.alpha_gate.to(dtype=dtype)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    dora_params = sum(
        p.numel()
        for n, p in model.backbone.named_parameters()
        if p.requires_grad and ("lora_" in n or "lora_magnitude_vector" in n)
    )
    head_params = trainable_params - dora_params
    trainable_pct = 100.0 * trainable_params / total_params
    print(
        f"[PART 1] Total params={total_params:,} | Trainable={trainable_params:,} ({trainable_pct:.3f}%) "
        f"[DoRA={dora_params:,}, Heads+Gate={head_params:,}]",
        flush=True,
    )

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    vocab_sz = tok.vocab_size

    configs = [
        {"batch_size": bs, "grad_checkpointing": gc_on}
        for bs in batch_sizes
        for gc_on in (False, True)
    ]

    results = []
    for cfg in configs:
        bs = cfg["batch_size"]
        gc_on = cfg["grad_checkpointing"]
        _set_grad_checkpointing(model.backbone, gc_on)

        trainable_list = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_list, lr=1e-4, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", init_scale=256.0) if use_fp16_amp else None

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        # Synthetic batch: bs anchor images + bs counterfactual images + bs 64-tok texts
        torch.manual_seed(42)
        img_anc = torch.randn(bs, 3, 384, 384, device=device, dtype=dtype)
        img_cf = (img_anc + 0.1 * torch.randn_like(img_anc)).to(dtype=dtype)
        input_ids = torch.randint(10, max(100, vocab_sz - 10), (bs, 64), device=device, dtype=torch.long)
        input_ids[:, -4:] = pad_id

        # Cached detached frozen prior embeddings & logits (as in Phase 2 pre-cached pipeline)
        with torch.no_grad():
            v0_anc = F.normalize(torch.randn(bs, dim, device=device, dtype=torch.float32), dim=-1)
            t0_anc = F.normalize(torch.randn(bs, dim, device=device, dtype=torch.float32), dim=-1)
            logits_frozen = 20.0 * (t0_anc @ v0_anc.T)

        step_latencies_ms = []
        nan_inf_count = 0
        scaler_skipped_steps = 0
        max_ortho_dot = 0.0
        dora_grad_nonzero = False
        head_grad_nonzero = False
        oom = False
        err_msg = None
        last_loss = None

        model.train()
        try:
            for step in range(5):
                torch.cuda.synchronize(device)
                t_start = time.perf_counter()

                optimizer.zero_grad(set_to_none=True)

                amp_ctx = (
                    torch.amp.autocast("cuda", dtype=torch.float16)
                    if use_fp16_amp
                    else nullcontext()
                )
                with amp_ctx:
                    imgs_both = torch.cat([img_anc, img_cf], dim=0)  # (2*bs, 3, 384, 384)
                    z_app_both, z_act_both = model.encode_images(imgs_both)
                    z_app_i, z_app_cf = z_app_both[:bs], z_app_both[bs:]
                    z_act_i, z_act_cf = z_act_both[:bs], z_act_both[bs:]

                    z_app_t, z_act_t, alpha = model.encode_texts(input_ids)

                    # Verify Gram-Schmidt orthogonality
                    dot_i = float((z_app_i * z_act_i).sum(dim=-1).abs().max().item())
                    dot_t = float((z_app_t * z_act_t).sum(dim=-1).abs().max().item())
                    max_ortho_dot = max(max_ortho_dot, dot_i, dot_t)

                    # Asymmetric contrastive loss in z_app (mask out item's own mined counterfactual)
                    scale = model.logit_scale.exp().clamp(max=100.0)
                    logits_app = scale * (z_app_t @ z_app_both.T)  # (bs, 2*bs)
                    cf_mask = torch.zeros_like(logits_app, dtype=torch.bool)
                    row_idx = torch.arange(bs, device=device)
                    cf_mask[row_idx, row_idx + bs] = True
                    logits_app = logits_app.masked_fill(cf_mask, -1e4)
                    labels = torch.arange(bs, device=device, dtype=torch.long)
                    loss_app = F.cross_entropy(logits_app, labels)

                    # Counterfactual margin loss in orthogonal action space z_act_orth
                    pos_act = (z_act_t * z_act_i).sum(dim=-1)
                    neg_act = (z_act_t * z_act_cf).sum(dim=-1)
                    loss_act = F.relu(0.2 - (pos_act - neg_act)).mean()

                    # Composed WiSE-FT retrieval embeddings + KL distillation vs cached frozen logits
                    e_i = model.compose_embeddings(v0_anc, z_app_i, z_act_i, alpha.detach())
                    e_t = model.compose_embeddings(t0_anc, z_app_t, z_act_t, alpha)
                    logits_theta = scale * (e_t @ e_i.T)
                    temp = 2.0
                    p_frozen = F.softmax(logits_frozen / temp, dim=-1)
                    log_p_theta = F.log_softmax(logits_theta / temp, dim=-1)
                    loss_kl = F.kl_div(log_p_theta, p_frozen, reduction="batchmean") * (temp ** 2)

                    loss = loss_app + 0.5 * loss_act + 0.5 * loss_kl

                if not torch.isfinite(loss):
                    nan_inf_count += 1

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()

                for n, p in model.named_parameters():
                    if p.requires_grad and p.grad is not None:
                        if not torch.isfinite(p.grad).all():
                            nan_inf_count += 1
                        if ("lora_" in n or "lora_magnitude_vector" in n) and p.grad.abs().sum().item() > 0:
                            dora_grad_nonzero = True
                        if ("head_" in n or "alpha_gate" in n) and p.grad.abs().sum().item() > 0:
                            head_grad_nonzero = True

                torch.nn.utils.clip_grad_norm_(trainable_list, 1.0)
                if scaler is not None:
                    prev_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < prev_scale:
                        scaler_skipped_steps += 1
                else:
                    optimizer.step()

                for p in trainable_list:
                    if not torch.isfinite(p).all():
                        nan_inf_count += 1

                torch.cuda.synchronize(device)
                step_ms = (time.perf_counter() - t_start) * 1000.0
                step_latencies_ms.append(round(step_ms, 2))
                last_loss = round(float(loss.item()), 5)
        except torch.cuda.OutOfMemoryError as exc:
            oom = True
            err_msg = str(exc).splitlines()[0]
            print(f"[PART 1 OOM] bs={bs}, grad_ckpt={gc_on}: {err_msg}", flush=True)

        peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        mean_ms = round(float(np.mean(step_latencies_ms)), 2) if step_latencies_ms else None
        steady_ms = (
            round(float(np.mean(step_latencies_ms[1:])), 2)
            if len(step_latencies_ms) > 1
            else mean_ms
        )
        anchor_ips = round(bs / (steady_ms / 1000.0), 2) if steady_ms else None
        total_ips = round((2 * bs) / (steady_ms / 1000.0), 2) if steady_ms else None

        entry = {
            "batch_size": bs,
            "images_per_step_including_cf": 2 * bs,
            "grad_checkpointing": gc_on,
            "oom": oom,
            "error": err_msg,
            "peak_vram_gb": peak_vram_gb,
            "step_latencies_ms": step_latencies_ms,
            "mean_step_ms": mean_ms,
            "steady_step_ms_steps2_to_5": steady_ms,
            "throughput_anchor_img_per_s": anchor_ips,
            "throughput_total_img_per_s": total_ips,
            "nan_inf_count": nan_inf_count,
            "scaler_skipped_steps": scaler_skipped_steps,
            "final_grad_scale": scaler.get_scale() if scaler is not None else None,
            "max_gram_schmidt_abs_dot": round(max_ortho_dot, 8),
            "dora_grad_nonzero": dora_grad_nonzero,
            "head_grad_nonzero": head_grad_nonzero,
            "final_loss": last_loss,
        }
        results.append(entry)
        print(
            f"[PART 1] bs={bs} gc={gc_on} | oom={oom} | peak_vram={peak_vram_gb:.3f} GB | "
            f"steady={steady_ms} ms ({anchor_ips} anchor img/s, {total_ips} total img/s) | "
            f"nan={nan_inf_count} | dora_grad={dora_grad_nonzero} | gs_dot={max_ortho_dot:.2e}",
            flush=True,
        )

        del optimizer, img_anc, img_cf, input_ids, v0_anc, t0_anc, logits_frozen
        gc.collect()
        torch.cuda.empty_cache()

    del model, peft_backbone, base_model, tok
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": SIGLIP2_ID,
        "dtype": dtype_str,
        "amp_grad_scaler": use_fp16_amp,
        "dora_config": {
            "use_dora": True,
            "r": 16,
            "lora_alpha": 32,
            "target_blocks": "top_6_vision_and_top_6_text",
            "target_projs": ["q_proj", "k_proj", "v_proj", "out_proj"],
            "num_target_modules": len(target_modules),
        },
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(trainable_pct, 4),
        "dora_params": dora_params,
        "heads_and_gate_params": head_params,
        "runs": results,
    }


def select_30_hard_queries(candidates: list[dict]) -> list[dict]:
    """Select 30 disjoint hard routed queries: 10 low-margin, 10 >64tok narrative/formal, 10 order/order2."""
    s1 = sorted(candidates, key=lambda x: x["margin_64"])[:10]
    for q in s1:
        q = dict(q)
    selected: list[dict] = []
    used: set[int] = set()

    for q in s1:
        item = dict(q)
        item["slice"] = "low_margin"
        selected.append(item)
        used.add(q["query_idx"])

    narr = sorted(
        [
            q
            for q in candidates
            if q["tok_len"] > 64 and q["change"] == "narrative" and q["query_idx"] not in used
        ],
        key=lambda x: (-x["tok_len"], x["margin_64"]),
    )[:5]
    form = sorted(
        [
            q
            for q in candidates
            if q["tok_len"] > 64 and q["change"] == "formal" and q["query_idx"] not in used
        ],
        key=lambda x: (-x["tok_len"], x["margin_64"]),
    )[:5]
    for q in narr + form:
        item = dict(q)
        item["slice"] = "truncated_narrative_formal"
        selected.append(item)
        used.add(q["query_idx"])

    ord1 = sorted(
        [q for q in candidates if q["change"] == "order" and q["query_idx"] not in used],
        key=lambda x: x["margin_64"],
    )[:5]
    ord2 = sorted(
        [q for q in candidates if q["change"] == "order2" and q["query_idx"] not in used],
        key=lambda x: x["margin_64"],
    )[:5]
    for q in ord1 + ord2:
        item = dict(q)
        item["slice"] = "order_perturbed"
        selected.append(item)
        used.add(q["query_idx"])

    assert len(selected) == 30, f"Expected 30 queries, got {len(selected)}"
    return selected


def extract_needed_gallery_images(
    selected_queries: list[dict],
    gal_zip: Path,
    extract_dir: Path,
) -> dict[str, Path]:
    import gdown

    extract_dir.mkdir(parents=True, exist_ok=True)
    needed_rels: set[str] = set()
    for q in selected_queries:
        needed_rels.update(q["top12_paths_64"])
    needed_names = {Path(r).name: r for r in needed_rels}
    print(f"[PART 2] Unique candidate images needed: {len(needed_rels)}", flush=True)

    # Check if already extracted
    resolved: dict[str, Path] = {}
    for p in extract_dir.rglob("*"):
        if p.is_file() and p.name in needed_names:
            resolved[needed_names[p.name]] = p
    if len(resolved) == len(needed_rels):
        print(f"[PART 2] All {len(resolved)} images already extracted.", flush=True)
        return resolved

    if not gal_zip.exists() or gal_zip.stat().st_size == 0:
        print(f"[PART 2] Downloading gallery.zip ({GALLERY_GDRIVE_ID}) via gdown...", flush=True)
        gdown.download(id=GALLERY_GDRIVE_ID, output=str(gal_zip), quiet=False)

    t0 = time.time()
    extracted_count = 0
    with zipfile.ZipFile(gal_zip, "r") as zf:
        members = zf.namelist()
        by_rel = {m.lstrip("./"): m for m in members}
        by_name = {Path(m).name: m for m in members if not m.endswith("/")}
        for rel in sorted(needed_rels):
            target_member = by_rel.get(rel) or by_name.get(Path(rel).name)
            if target_member is None:
                raise FileNotFoundError(f"Candidate {rel} not found inside {gal_zip}")
            out_file = extract_dir / rel
            if not out_file.exists():
                out_file.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(target_member) as src, open(out_file, "wb") as dst:
                    dst.write(src.read())
                extracted_count += 1
            resolved[rel] = out_file

    print(
        f"[PART 2] Selectively extracted {extracted_count} images (total {len(resolved)}/{len(needed_rels)}) "
        f"in {time.time() - t0:.2f}s",
        flush=True,
    )
    return resolved


def resize_for_qwen3(im: Image.Image, max_side: int = 384) -> Image.Image:
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    nw = max(64, int(round(w * scale / 32.0)) * 32)
    nh = max(64, int(round(h * scale / 32.0)) * 32)
    return im.resize((nw, nh))


def run_part2_reranker_check(
    device: torch.device,
    candidates_path: Path,
    data_dir: Path,
    dtype_str: str = "bfloat16",
) -> dict:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    print("\n" + "=" * 70, flush=True)
    print(
        f"[PART 2] Real PAB2026 Qwen3-VL-Reranker-2B Reality Check (30 Hard Queries, {dtype_str})",
        flush=True,
    )
    print("=" * 70, flush=True)

    all_cands = json.loads(candidates_path.read_text())
    selected = select_30_hard_queries(all_cands)

    gal_zip = data_dir / "gallery.zip"
    extract_dir = data_dir / "selected_gallery_subset"
    img_lookup = extract_needed_gallery_images(selected, gal_zip, extract_dir)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float16
    t_load = time.time()
    processor = AutoProcessor.from_pretrained(RERANKER_ID, padding_side="left")
    lm = Qwen3VLForConditionalGeneration.from_pretrained(RERANKER_ID, torch_dtype=dtype).to(device).eval()

    tok_yes = processor.tokenizer.get_vocab()["yes"]
    tok_no = processor.tokenizer.get_vocab()["no"]
    w_diff = (lm.lm_head.weight.data[tok_yes] - lm.lm_head.weight.data[tok_no]).float().to(device)
    backbone = lm.model
    del lm.lm_head
    torch.cuda.empty_cache()
    print(f"[PART 2] Loaded {RERANKER_ID} in {dtype} in {time.time() - t_load:.1f}s", flush=True)

    instruct = (
        "Retrieve the pedestrian image that accurately matches the query's "
        "person appearance, scene, and specific normal or anomalous action."
    )

    latencies_ms: list[float] = []
    all_logits: list[float] = []
    all_probs: list[float] = []
    query_margins_logit: list[float] = []
    query_margins_prob: list[float] = []
    nan_count = 0
    per_query_results = []

    t_eval_start = time.time()
    for qi, q in enumerate(selected):
        q_text = q["caption"]
        cand_paths = q["top12_paths_64"]
        cand_scores_b0 = q["top12_scores_64"]
        q_logits = []
        q_probs = []

        for rel in cand_paths:
            im = resize_for_qwen3(Image.open(img_lookup[rel]).convert("RGB"), max_side=384)
            msgs = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".',
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "<Instruct>: " + instruct},
                        {"type": "text", "text": "<Query>:"},
                        {"type": "text", "text": q_text},
                        {"type": "text", "text": "\n<Document>:"},
                        {"type": "image", "image": im},
                    ],
                },
            ]
            inputs = processor.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(device)

            torch.cuda.synchronize(device)
            ts = time.perf_counter()
            with torch.no_grad():
                h = backbone(**inputs).last_hidden_state[:, -1].float()
                logit = float((h @ w_diff).item())
            torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - ts) * 1000.0)

            if not np.isfinite(logit):
                nan_count += 1
                logit = 0.0
            prob = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit)))))
            q_logits.append(round(logit, 4))
            q_probs.append(round(prob, 6))
            all_logits.append(logit)
            all_probs.append(prob)

        order = np.argsort(-np.array(q_logits))
        top1_new_idx = int(order[0])
        top2_new_idx = int(order[1])
        margin_logit = float(q_logits[top1_new_idx] - q_logits[top2_new_idx])
        margin_prob = float(q_probs[top1_new_idx] - q_probs[top2_new_idx])
        query_margins_logit.append(margin_logit)
        query_margins_prob.append(margin_prob)

        b0_top1_path = cand_paths[0]
        rerank_top1_path = cand_paths[top1_new_idx]
        flipped = top1_new_idx != 0
        b0_top1_new_rank = int(np.where(order == 0)[0][0]) + 1

        per_query_results.append(
            {
                "query_idx": q["query_idx"],
                "query_index": q["query_index"],
                "slice": q["slice"],
                "change": q["change"],
                "tok_len": q["tok_len"],
                "caption": q_text,
                "b0_top1_path": b0_top1_path,
                "b0_top1_score": round(float(cand_scores_b0[0]), 6),
                "b0_margin_64": round(float(q["margin_64"]), 6),
                "reranker_top1_path": rerank_top1_path,
                "reranker_top1_logit": q_logits[top1_new_idx],
                "reranker_top1_prob": q_probs[top1_new_idx],
                "reranker_margin_logit": round(margin_logit, 4),
                "reranker_margin_prob": round(margin_prob, 6),
                "flipped_top1": flipped,
                "reranker_top1_b0_rank": top1_new_idx + 1,
                "b0_top1_new_rank": b0_top1_new_rank,
                "top12_paths_64": cand_paths,
                "top12_scores_64": cand_scores_b0,
                "top12_reranker_logits": q_logits,
                "top12_reranker_probs": q_probs,
            }
        )
        if (qi + 1) % 5 == 0:
            print(
                f"[PART 2] {qi + 1}/30 queries ({len(latencies_ms)} passes) | "
                f"mean={np.mean(latencies_ms):.1f} ms/pass | "
                f"flips={sum(1 for r in per_query_results if r['flipped_top1'])}/{qi + 1}",
                flush=True,
            )

    total_rerank_s = time.time() - t_eval_start
    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
    mean_ms = float(np.mean(latencies_ms))
    proj_7800_s = 7800.0 * mean_ms / 1000.0

    slice_names = ["low_margin", "truncated_narrative_formal", "order_perturbed"]
    flip_by_slice = {}
    for sname in slice_names:
        sub = [r for r in per_query_results if r["slice"] == sname]
        flips = sum(1 for r in sub if r["flipped_top1"])
        flip_by_slice[sname] = {
            "n": len(sub),
            "flipped": flips,
            "flip_rate_pct": round(100.0 * flips / max(len(sub), 1), 2),
        }

    total_flips = sum(1 for r in per_query_results if r["flipped_top1"])

    summary = {
        "model_id": RERANKER_ID,
        "dtype": dtype_str,
        "n_queries": len(selected),
        "n_candidates_per_query": 12,
        "total_passes": len(latencies_ms),
        "unique_candidate_images": len(img_lookup),
        "peak_vram_gb": peak_vram_gb,
        "ms_per_pass_mean": round(mean_ms, 2),
        "ms_per_pass_p50": round(float(np.percentile(latencies_ms, 50)), 2),
        "ms_per_pass_p95": round(float(np.percentile(latencies_ms, 95)), 2),
        "total_rerank_s": round(total_rerank_s, 2),
        "projected_7800_passes_s": round(proj_7800_s, 1),
        "projected_7800_passes_min": round(proj_7800_s / 60.0, 2),
        "nan_count": nan_count,
        "score_distribution": {
            "logits": {
                "min": round(float(np.min(all_logits)), 4),
                "median": round(float(np.median(all_logits)), 4),
                "max": round(float(np.max(all_logits)), 4),
                "mean": round(float(np.mean(all_logits)), 4),
                "top1_top2_margin_median": round(float(np.median(query_margins_logit)), 4),
                "top1_top2_margin_mean": round(float(np.mean(query_margins_logit)), 4),
            },
            "probs": {
                "min": round(float(np.min(all_probs)), 6),
                "median": round(float(np.median(all_probs)), 6),
                "max": round(float(np.max(all_probs)), 6),
                "mean": round(float(np.mean(all_probs)), 6),
                "top1_top2_margin_median": round(float(np.median(query_margins_prob)), 6),
                "top1_top2_margin_mean": round(float(np.mean(query_margins_prob)), 6),
            },
        },
        "top1_flip_vs_b0": {
            "overall": {
                "n": len(per_query_results),
                "flipped": total_flips,
                "flip_rate_pct": round(100.0 * total_flips / len(per_query_results), 2),
            },
            "by_slice": flip_by_slice,
        },
        "per_query_results": per_query_results,
    }
    print(
        f"[PART 2 SUMMARY] peak_vram={peak_vram_gb:.3f} GB | {mean_ms:.2f} ms/pass | "
        f"proj_7800={proj_7800_s / 60.0:.2f} min | nan={nan_count} | "
        f"flips={total_flips}/30 ({summary['top1_flip_vs_b0']['overall']['flip_rate_pct']}%)",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0C Colab L4 Pre-Flight Check")
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("/content/data/real_test_top12_candidates.json"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("/content/data"))
    parser.add_argument("--out", type=Path, default=Path("/content/out/report.json"))
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16"],
        default="bfloat16",
        help="Compute dtype for Part 1 and Part 2 (default: bfloat16 for L4; use float16 for T4).",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        default=["16", "32"],
        help="Part 1 batch sizes to benchmark (space- or comma-separated, default: 16 32).",
    )
    args = parser.parse_args()
    batch_sizes = _parse_batch_sizes(args.batch_sizes)

    assert torch.cuda.is_available(), "CUDA GPU is required"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(
        f"[PREFLIGHT] GPU={gpu_name} ({gpu_mem_gb} GB), torch={torch.__version__}, "
        f"dtype={args.dtype}, batch_sizes={batch_sizes}",
        flush=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    part1 = run_part1_vram_benchmark(device, dtype_str=args.dtype, batch_sizes=batch_sizes)
    part2 = run_part2_reranker_check(device, args.candidates, args.data_dir, dtype_str=args.dtype)

    report = {
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_total_vram_gb": gpu_mem_gb,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "dtype": args.dtype,
            "batch_sizes": batch_sizes,
        },
        "part1_wise_ortho_dora_vram": part1,
        "part2_qwen3_reranker_real_test": part2,
    }
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\n[PREFLIGHT] Saved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
