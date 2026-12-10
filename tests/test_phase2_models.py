"""Fast CPU unit tests for Phase 2 Pillar 1 (WiSE-Ortho-DoRA, losses, and training)."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import SiglipConfig, SiglipModel

from src.models import (
    AlphaGate,
    CCTVAugmentation,
    ResidualSubspaceHead,
    SigLIP2Wrapper,
    WebDatasetCounterfactualDataset,
    WiSEOrthoDoRA,
    WiSEOrthoLoss,
    action_counterfactual_loss,
    appearance_infonce_loss,
    build_cosine_scheduler,
    build_top_k_target_modules,
    compose_wise_embedding,
    compute_subspace_disagreement,
    gram_schmidt_orthogonalize,
    kl_distillation_loss,
    load_counterfactual_index,
    load_given_counterfactuals,
    run_training_steps,
)
from src.models.train import make_collate_fn


def _make_tiny_siglip_backbone(
    dim: int = 32,
    num_layers: int = 4,
    image_size: int = 28,
    patch_size: int = 14,
    vocab_size: int = 128,
    max_pos: int = 16,
) -> SiglipModel:
    """Create a tiny in-memory SiglipModel without any Hugging Face downloads."""
    cfg = SiglipConfig(
        vision_config={
            "hidden_size": dim,
            "intermediate_size": dim * 2,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 4,
            "image_size": image_size,
            "patch_size": patch_size,
        },
        text_config={
            "hidden_size": dim,
            "intermediate_size": dim * 2,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 4,
            "vocab_size": vocab_size,
            "max_position_embeddings": max_pos,
        },
    )
    return SiglipModel(cfg)


class _SyntheticBatchDataset(Dataset[dict[str, torch.Tensor | bool]]):
    def __init__(self, n_samples: int = 8, dim: int = 32, image_size: int = 28, seq_len: int = 16) -> None:
        torch.manual_seed(123)
        self.pixel_values = torch.randn(n_samples, 3, image_size, image_size)
        self.cf_pixel_values = torch.randn(n_samples, 3, image_size, image_size)
        self.has_cf = torch.ones(n_samples, dtype=torch.bool)
        self.input_ids = torch.randint(1, 100, (n_samples, seq_len), dtype=torch.long)
        self.attention_mask = torch.ones(n_samples, seq_len, dtype=torch.long)
        self.v0 = F.normalize(torch.randn(n_samples, dim), dim=-1)
        self.t0 = F.normalize(torch.randn(n_samples, dim), dim=-1)

    def __len__(self) -> int:
        return self.pixel_values.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | bool]:
        return {
            "pixel_values": self.pixel_values[idx],
            "cf_pixel_values": self.cf_pixel_values[idx],
            "has_cf": bool(self.has_cf[idx].item()),
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "v0": self.v0[idx],
            "t0": self.t0[idx],
        }


def test_gram_schmidt_orthogonality_and_collinear_edge_case() -> None:
    torch.manual_seed(0)
    z_app = torch.randn(16, 64, requires_grad=True)
    z_act = torch.randn(16, 64, requires_grad=True)
    z_act_tilde = gram_schmidt_orthogonalize(z_act, z_app)

    u_app = F.normalize(z_app, dim=-1)
    dots = (u_app * z_act_tilde).sum(dim=-1).abs()
    norms = z_act_tilde.norm(dim=-1)
    assert torch.all(dots < 1e-5)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Verify gradients flow through both inputs
    z_act_tilde.sum().backward()
    assert z_app.grad is not None and torch.isfinite(z_app.grad).all()
    assert z_act.grad is not None and torch.isfinite(z_act.grad).all()

    # Exact collinear & negative collinear edge cases must still give <z_app, z_act_tilde> == 0 and unit norm
    base = F.normalize(torch.randn(6, 32), dim=-1)
    collinear_pos = base.clone()
    collinear_neg = -3.5 * base
    for bad_act in (collinear_pos, collinear_neg):
        orth = gram_schmidt_orthogonalize(bad_act, base)
        assert torch.all((base * orth).sum(dim=-1).abs() < 1e-5)
        assert torch.allclose(orth.norm(dim=-1), torch.ones(6), atol=1e-5)


def test_residual_head_and_alpha_gate_invariants() -> None:
    torch.manual_seed(1)
    head = ResidualSubspaceHead(dim=32, hidden_dim=16)
    x = F.normalize(torch.randn(5, 32), dim=-1)
    y = head(x)
    # Zero-initialized residual branch starts at identity on normalized inputs
    assert torch.allclose(y, x, atol=1e-5)
    assert torch.allclose(y.norm(dim=-1), torch.ones(5), atol=1e-5)

    gate = AlphaGate(dim=32, hidden_dim=16)
    alpha = gate(x)
    assert alpha.shape == (5,)
    assert torch.all((alpha > 0.0) & (alpha < 1.0))


def test_compose_wise_embedding_norm_and_boundaries() -> None:
    torch.manual_seed(2)
    bsz, dim = 4, 24
    v0 = F.normalize(torch.randn(bsz, dim), dim=-1)
    z_app = F.normalize(torch.randn(bsz, dim), dim=-1)
    z_act = gram_schmidt_orthogonalize(torch.randn(bsz, dim), z_app)
    alpha = torch.tensor([0.1, 0.4, 0.7, 0.9])

    # General beta/alpha preserves unit L2 norm
    emb = compose_wise_embedding(v0, z_app, z_act, beta=0.5, alpha=alpha)
    assert emb.shape == (bsz, 3 * dim)
    assert torch.allclose(emb.norm(dim=-1), torch.ones(bsz), atol=1e-5)

    # beta=0 reduces purely to frozen v0 in first block
    emb_b0 = compose_wise_embedding(v0, z_app, z_act, beta=0.0, alpha=alpha)
    assert torch.allclose(emb_b0[:, :dim], v0, atol=1e-5)
    assert torch.allclose(emb_b0[:, dim:], torch.zeros(bsz, 2 * dim), atol=1e-6)

    # beta=1 zeros out v0; alpha=0 keeps only z_app; alpha=1 keeps only z_act
    emb_b1_a0 = compose_wise_embedding(v0, z_app, z_act, beta=1.0, alpha=0.0)
    assert torch.allclose(emb_b1_a0[:, :dim], torch.zeros(bsz, dim), atol=1e-6)
    assert torch.allclose(emb_b1_a0[:, dim : 2 * dim], z_app, atol=1e-5)
    assert torch.allclose(emb_b1_a0[:, 2 * dim :], torch.zeros(bsz, dim), atol=1e-6)

    emb_b1_a1 = compose_wise_embedding(v0, z_app, z_act, beta=1.0, alpha=1.0)
    assert torch.allclose(emb_b1_a1[:, : 2 * dim], torch.zeros(bsz, 2 * dim), atol=1e-6)
    assert torch.allclose(emb_b1_a1[:, 2 * dim :], z_act, atol=1e-5)


def test_compute_subspace_disagreement_exact_jaccard() -> None:
    # Gallery of 10 orthonormal basis vectors
    gallery = torch.eye(10)
    # Query 0: identical top-5 ({0,1,2,3,4}) -> disagreement = 0.0
    # Query 1: disjoint top-5 ({0..4} vs {5..9}) -> disagreement = 1.0
    # Query 2: 3 shared ({0,1,2,3,4} vs {2,3,4,5,6}) -> |inter|=3, |union|=7 -> 1 - 3/7 = 4/7
    txt_app = torch.zeros(3, 10)
    txt_act = torch.zeros(3, 10)

    for idx, score in enumerate([10, 9, 8, 7, 6]):
        txt_app[0, idx] = score
        txt_act[0, idx] = score
        txt_app[1, idx] = score
        txt_act[1, idx + 5] = score
        txt_app[2, idx] = score
        txt_act[2, idx + 2] = score

    dis = compute_subspace_disagreement(gallery, txt_app, gallery, txt_act, top_k=5)
    assert isinstance(dis, torch.Tensor)
    assert torch.allclose(dis, torch.tensor([0.0, 1.0, 1.0 - 3.0 / 7.0]), atol=1e-6)

    # Also verify NumPy input/output support
    dis_np = compute_subspace_disagreement(
        gallery.numpy(), txt_app.numpy(), gallery.numpy(), txt_act.numpy(), top_k=5
    )
    assert isinstance(dis_np, np.ndarray)
    assert np.allclose(dis_np, np.array([0.0, 1.0, 1.0 - 3.0 / 7.0], dtype=np.float32), atol=1e-6)


def test_losses_masking_and_finite_gradients() -> None:
    torch.manual_seed(4)
    bsz, dim = 6, 32
    img_app = F.normalize(torch.randn(bsz, dim), dim=-1).requires_grad_(True)
    txt_app = F.normalize(torch.randn(bsz, dim), dim=-1).requires_grad_(True)
    cf_img_app = img_app.detach().clone().requires_grad_(True)  # exact visual match to anchor

    # Masking out the counterfactual pair prevents appearance InfoNCE from penalizing high similarity
    cf_mask = torch.zeros(bsz, 2 * bsz, dtype=torch.bool)
    cf_mask[torch.arange(bsz), bsz + torch.arange(bsz)] = True
    all_img = torch.cat([img_app, cf_img_app], dim=0)

    loss_masked = appearance_infonce_loss(all_img, txt_app, logit_scale=20.0, cf_mask=cf_mask)
    loss_unmasked = appearance_infonce_loss(all_img, txt_app, logit_scale=20.0, cf_mask=None)
    assert torch.isfinite(loss_masked) and torch.isfinite(loss_unmasked)
    assert loss_masked.item() < loss_unmasked.item()

    # Action counterfactual loss decreases when positive > counterfactual
    img_act = F.normalize(torch.randn(bsz, dim), dim=-1).requires_grad_(True)
    txt_act = F.normalize(img_act.detach() + 0.05 * torch.randn(bsz, dim), dim=-1).requires_grad_(True)
    cf_img_act = F.normalize(-img_act.detach() + 0.05 * torch.randn(bsz, dim), dim=-1).requires_grad_(True)
    loss_act_good = action_counterfactual_loss(img_act, txt_act, cf_img_act, margin=0.25, temp=0.07)
    loss_act_bad = action_counterfactual_loss(cf_img_act, txt_act, img_act, margin=0.25, temp=0.07)
    assert loss_act_good.item() < loss_act_bad.item()

    # KL distillation is zero when student == teacher and >0 otherwise
    teacher_sims = torch.randn(bsz, bsz)
    kl_zero = kl_distillation_loss(teacher_sims, teacher_sims, temp=0.07)
    assert kl_zero.item() < 1e-6

    student_sims = (txt_app @ img_app.T).requires_grad_(True)
    criterion = WiSEOrthoLoss(lambda1=0.5, lambda2=0.5, margin=0.25, temp=0.07)
    total, metrics = criterion(
        img_app=img_app,
        txt_app=txt_app,
        img_act=img_act,
        txt_act=txt_act,
        student_sims=student_sims,
        teacher_sims=teacher_sims,
        logit_scale=20.0,
        cf_img_app=cf_img_app,
        cf_img_act=cf_img_act,
    )
    assert torch.isfinite(total)
    assert set(metrics.keys()) == {"loss_total", "loss_app", "loss_act", "loss_kl"}

    # Placeholder (invalid) counterfactual columns must not change L_app, whatever they contain.
    valid = torch.tensor([True, False, True, False, True, True])
    kw = dict(img_app=img_app.detach(), txt_app=txt_app.detach(), img_act=img_act.detach(),
              txt_act=txt_act.detach(), student_sims=student_sims.detach(), teacher_sims=teacher_sims,
              logit_scale=20.0, cf_valid_mask=valid)
    cf_a = cf_img_app.detach().clone()
    cf_b = cf_a.clone()
    cf_b[~valid] = F.normalize(torch.randn(int((~valid).sum()), dim), dim=-1)
    _, m_a = criterion(cf_img_app=cf_a, cf_img_act=cf_img_act.detach(), **kw)
    _, m_b = criterion(cf_img_app=cf_b, cf_img_act=cf_img_act.detach(), **kw)
    assert abs(m_a["loss_app"] - m_b["loss_app"]) < 1e-6

    total.backward()
    for t in (img_app, txt_app, img_act, txt_act, cf_img_app, cf_img_act):
        assert t.grad is not None and torch.isfinite(t.grad).all()


@pytest.mark.parametrize("mode", ["wise_ortho_dora", "vanilla_dora"])
def test_wise_ortho_dora_forward_backward_and_checkpoint_roundtrip(tmp_path: Path, mode: str) -> None:
    torch.manual_seed(7)
    backbone = _make_tiny_siglip_backbone(dim=32, num_layers=4, image_size=28, patch_size=14)
    targets = build_top_k_target_modules(backbone, n_dora_layers=2)
    assert len(targets) == 2 * 2 * 4  # 2 vision + 2 text layers * 4 projections

    model = WiSEOrthoDoRA(
        backbone=backbone,
        mode=mode,  # type: ignore[arg-type]
        n_dora_layers=2,
        dora_r=4,
        dora_alpha=8,
        beta=0.5,
    )

    wrapper = SigLIP2Wrapper(model.backbone)
    pv = torch.randn(3, 3, 28, 28)
    ids = torch.randint(1, 100, (3, 16))
    attn = torch.ones(3, 16, dtype=torch.long)
    assert torch.allclose(wrapper.encode_images(pv).norm(dim=-1), torch.ones(3), atol=1e-5)

    out = model(pixel_values=pv, input_ids=ids, attention_mask=attn)
    img_out = out["image"]
    txt_out = out["text"]
    assert torch.allclose(img_out["emb"].norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(txt_out["emb"].norm(dim=-1), torch.ones(3), atol=1e-5)

    if mode == "wise_ortho_dora":
        assert "z_app" in img_out and "z_act" in img_out and "alpha" in txt_out
        assert torch.all((img_out["z_app"] * img_out["z_act"]).sum(dim=-1).abs() < 1e-5)
        assert torch.all((txt_out["z_app"] * txt_out["z_act"]).sum(dim=-1).abs() < 1e-5)
        loss = (txt_out["emb"] * img_out["emb"]).sum() + (txt_out["z_act"] * img_out["z_act"]).sum()
    else:
        assert "z_app" not in img_out
        loss = (txt_out["emb"] * img_out["emb"]).sum()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    optimizer.zero_grad()
    loss.backward()

    # Confirm DoRA adapters receive finite non-zero gradients while base weights stay frozen
    dora_grads = [
        p.grad
        for n, p in model.named_parameters()
        if p.requires_grad and ("lora_" in n or "lora_magnitude_vector" in n)
    ]
    assert len(dora_grads) > 0
    assert any(g is not None and g.abs().sum().item() > 0 for g in dora_grads)
    frozen_with_grad = [
        n for n, p in model.named_parameters() if (not p.requires_grad) and (p.grad is not None)
    ]
    assert frozen_with_grad == []

    optimizer.step()

    ckpt_path = tmp_path / f"{mode}_ckpt.pt"
    model.save_checkpoint(ckpt_path, optimizer=optimizer, epoch=1, global_step=5)

    # Restore into a fresh model instance with the same frozen base weights and verify identical outputs
    torch.manual_seed(7)
    backbone_fresh = _make_tiny_siglip_backbone(dim=32, num_layers=4, image_size=28, patch_size=14)
    model_fresh = WiSEOrthoDoRA(
        backbone=backbone_fresh,
        mode=mode,  # type: ignore[arg-type]
        n_dora_layers=2,
        dora_r=4,
        dora_alpha=8,
        beta=0.5,
    )
    meta = model_fresh.load_checkpoint(ckpt_path, map_location="cpu")
    assert meta["epoch"] == 1 and meta["global_step"] == 5

    model.eval()
    model_fresh.eval()
    with torch.no_grad():
        out_orig = model(pixel_values=pv, input_ids=ids, attention_mask=attn)
        out_restored = model_fresh(pixel_values=pv, input_ids=ids, attention_mask=attn)
    assert torch.allclose(out_orig["image"]["emb"], out_restored["image"]["emb"], atol=1e-5)
    assert torch.allclose(out_orig["text"]["emb"], out_restored["text"]["emb"], atol=1e-5)


def test_two_step_training_dry_run_cpu(tmp_path: Path) -> None:
    torch.manual_seed(11)
    backbone = _make_tiny_siglip_backbone(dim=32, num_layers=4, image_size=28, patch_size=14)
    model = WiSEOrthoDoRA(
        backbone=backbone,
        mode="wise_ortho_dora",
        n_dora_layers=2,
        dora_r=4,
        dora_alpha=8,
        beta=0.5,
    )
    ds = _SyntheticBatchDataset(n_samples=8, dim=32, image_size=28, seq_len=16)
    dl = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=make_collate_fn())

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    scheduler = build_cosine_scheduler(optimizer, total_steps=2, warmup_steps=1)
    loss_fn = WiSEOrthoLoss(lambda1=0.5, lambda2=0.5)

    out_dir = tmp_path / "dry_run"
    summary = run_training_steps(
        model=model,
        dataloader=dl,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        device="cpu",
        dtype="float32",
        max_steps=2,
        epochs=1,
        grad_accum=2,
        output_dir=out_dir,
        log_every=1,
        save_every=2,
    )

    assert summary["global_step"] == 2
    metrics_file = out_dir / "metrics.jsonl"
    ckpt_file = out_dir / "checkpoint_latest.pt"
    step_ckpt = out_dir / "checkpoint_step_0000002.pt"
    assert metrics_file.exists()
    assert ckpt_file.exists()
    assert step_ckpt.exists()

    lines = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert [row["step"] for row in lines] == [1, 2]
    for row in lines:
        assert np.isfinite(row["loss_total"])
        assert np.isfinite(row["loss_app"])
        assert np.isfinite(row["loss_act"])
        assert np.isfinite(row["loss_kl"])


def test_webdataset_tar_counterfactual_and_cctv_aug(tmp_path: Path) -> None:
    tar_path = tmp_path / "train-00000.tar"
    samples = [
        ("0_0", "Person walking in red coat", (220, 40, 40)),
        ("0_1", "Person running in red coat", (200, 50, 50)),
    ]
    with tarfile.open(tar_path, "w") as tf:
        for sid, caption, color in samples:
            img = Image.new("RGB", (64, 64), color=color)
            img_buf = io.BytesIO()
            img.save(img_buf, format="JPEG", quality=90)
            img_bytes = img_buf.getvalue()
            ti = tarfile.TarInfo(name=f"{sid}.jpg")
            ti.size = len(img_bytes)
            tf.addfile(ti, io.BytesIO(img_bytes))

            meta_bytes = json.dumps({"image_id": sid, "caption": caption, "image": f"{sid}.jpg"}).encode("utf-8")
            tj = tarfile.TarInfo(name=f"{sid}.json")
            tj.size = len(meta_bytes)
            tf.addfile(tj, io.BytesIO(meta_bytes))

    pq_path = tmp_path / "counterfactual_index.parquet"
    table = pa.table({"image_id": ["0_0", "0_1"], "cf_image_ids": [["0_1"], ["0_0"]]})
    pq.write_table(table, pq_path)

    img_embs = np.eye(2, 16, dtype=np.float16)
    txt_embs = np.eye(2, 16, dtype=np.float16)
    np.save(tmp_path / "img.npy", img_embs)
    np.save(tmp_path / "txt.npy", txt_embs)
    (tmp_path / "ids.json").write_text(json.dumps(["0_0", "0_1"]), encoding="utf-8")

    cf_map = load_counterfactual_index(pq_path)
    assert cf_map == {"0_0": ["0_1"], "0_1": ["0_0"]}

    aug = CCTVAugmentation(image_size=28, blur_prob=1.0, jpeg_prob=1.0, enabled=True)
    ds = WebDatasetCounterfactualDataset(
        tar_source=tmp_path,
        transform=aug,
        counterfactual_map=cf_map,
        frozen_img_embs_path=tmp_path / "img.npy",
        frozen_txt_embs_path=tmp_path / "txt.npy",
        frozen_ids_json=tmp_path / "ids.json",
    )
    assert len(ds) == 2
    item0 = ds[0]
    assert item0["pixel_values"].shape == (3, 28, 28)
    assert item0["cf_pixel_values"].shape == (3, 28, 28)
    assert item0["has_cf"] is True
    assert item0["v0"].shape == (16,)
    assert item0["t0"].shape == (16,)


def test_given_counterfactual_preferred_over_mined(tmp_path: Path) -> None:
    colors = {"0_0": (220, 40, 40), "0_1": (40, 220, 40), "0_2": (40, 40, 220)}
    with tarfile.open(tmp_path / "train-00000.tar", "w") as tf:
        for sid, color in colors.items():
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), color=color).save(buf, format="PNG")
            ti = tarfile.TarInfo(name=f"{sid}.png")
            ti.size = len(buf.getvalue())
            tf.addfile(ti, io.BytesIO(buf.getvalue()))
            meta = json.dumps({"image_id": sid, "caption": sid, "image": f"{sid}.png"}).encode("utf-8")
            tj = tarfile.TarInfo(name=f"{sid}.json")
            tj.size = len(meta)
            tf.addfile(tj, io.BytesIO(meta))

    pq_path = tmp_path / "merged.parquet"
    # 0_0: given twin 0_2 listed first, mined twin 0_1 second; 0_1: mined only.
    pq.write_table(
        pa.table({
            "image_id": ["0_0", "0_1"],
            "cf_image_ids": [["0_2", "0_1"], ["0_0"]],
            "cf_is_given": [[True, False], [False]],
        }),
        pq_path,
    )
    cf_map = load_counterfactual_index(pq_path)
    given = load_given_counterfactuals(pq_path)
    assert given == {"0_0": "0_2"}
    # Indices without the flag column produce no given twins.
    plain = tmp_path / "plain.parquet"
    pq.write_table(pa.table({"image_id": ["0_0"], "cf_image_ids": [["0_1"]]}), plain)
    assert load_given_counterfactuals(plain) == {}

    aug = CCTVAugmentation(image_size=16, enabled=False)
    blue_first = lambda item: item["cf_pixel_values"][2].mean() > item["cf_pixel_values"][1].mean()  # noqa: E731

    ds = WebDatasetCounterfactualDataset(tmp_path, transform=aug, counterfactual_map=cf_map,
                                         given_cf_map=given, given_cf_prob=1.0)
    assert all(blue_first(ds[0]) for _ in range(20))  # always the given (blue) twin

    ds_uniform = WebDatasetCounterfactualDataset(tmp_path, transform=aug, counterfactual_map=cf_map,
                                                 given_cf_map=given, given_cf_prob=0.0)
    picks = {bool(blue_first(ds_uniform[0])) for _ in range(60)}
    assert picks == {True, False}  # uniform over given + mined
