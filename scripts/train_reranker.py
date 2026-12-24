#!/usr/bin/env python3
"""Fine-tune Qwen3-VL-Reranker-2B with LoRA on the PAB2026 train core-set (listwise hard-negative groups).

Pipeline (all steps resume from ``--out-dir``):
  1. read captions (core-set zip or tars) and the frozen SigLIP2 embeddings (``mined/siglip2-so400m-384``);
  2. split anchors into train / val, mine a hard pool per anchor (``hard_pool.npz``, reused on resume);
  3. train LoRA with softmax CE over groups of 1 positive + ``G - 1`` negatives, same prompt and score as M3;
  4. every ``--eval-every`` steps: group accuracy / MRR on fixed val groups (step 0 = base model);
  5. every ``--save-every`` steps: adapter + optimizer state in ``ckpt/step_NNNNNN`` (optionally mirrored to HF);
  6. at the end: ``adapter_final/`` and ``merged/`` (full model, loadable with ``QwenVLReranker(model_id = ...)``).

Example (H100):
  python scripts/train_reranker.py --train-zip data/zips/train_coreset_200k.zip \
      --mined-dir data/mined/siglip2-so400m-384 --out-dir runs/m3ft_r16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.rerank.finetune import (  # noqa: E402
    GroupCollator,
    GroupDataset,
    ImageStore,
    cosine_lr,
    group_loss,
    group_metrics,
    load_cf_twins,
    load_for_training,
    load_train_rows,
    mine_hard_pool,
    pair_logits,
    save_merged,
)
from src.rerank.qwen_reranker import DEFAULT_RERANK_INSTRUCT, DEFAULT_RERANKER_MODEL_ID  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush = True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required = True)
    src.add_argument("--train-zip", help = "train_coreset_200k.zip (images/<id>.webp + annotations.jsonl)")
    src.add_argument("--train-tars", help = "directory of WebDataset train tars")
    p.add_argument("--mined-dir", required = True, help = "ids.json, txt_embs_fp16.npy, img_embs_fp16.npy, "
                   "counterfactual_index_merged.parquet")
    p.add_argument("--out-dir", required = True)
    p.add_argument("--model-id", default = DEFAULT_RERANKER_MODEL_ID)
    p.add_argument("--instruct", default = DEFAULT_RERANK_INSTRUCT)
    # data
    p.add_argument("--n-train", type = int, default = 60000, help = "train anchors (captions); 0 = all")
    p.add_argument("--n-val", type = int, default = 500)
    p.add_argument("--group-size", type = int, default = 8)
    p.add_argument("--val-group-size", type = int, default = 16)
    p.add_argument("--pool", type = int, default = 32, help = "hard pool size per anchor")
    p.add_argument("--hard-top", type = int, default = 32, help = "sample hard negatives from the pool's top N")
    p.add_argument("--max-text-cos", type = float, default = 0.9, help = "false-negative guard (caption-caption)")
    p.add_argument("--max-img-cos", type = float, default = 0.97, help = "near-duplicate guard (image-image)")
    p.add_argument("--cf-prob", type = float, default = 0.5, help = "chance of one counterfactual twin per group")
    p.add_argument("--n-random", type = int, default = 1, help = "random negatives per group")
    p.add_argument("--aug-prob", type = float, default = 0.5, help = "CCTV degradation per image")
    p.add_argument("--max-side", type = int, default = 384)
    # optimisation
    p.add_argument("--groups-per-step", type = int, default = 4, help = "groups per forward (micro-batch)")
    p.add_argument("--grad-accum", type = int, default = 4)
    p.add_argument("--epochs", type = int, default = 1)
    p.add_argument("--max-steps", type = int, default = 0, help = "optimizer steps; 0 = epochs x steps/epoch")
    p.add_argument("--lr", type = float, default = 1e-4)
    p.add_argument("--warmup", type = int, default = 100)
    p.add_argument("--weight-decay", type = float, default = 0.0)
    p.add_argument("--tau", type = float, default = 1.0, help = "softmax temperature on the yes-no logits")
    p.add_argument("--bce-weight", type = float, default = 0.0)
    p.add_argument("--lora-r", type = int, default = 16)
    p.add_argument("--lora-alpha", type = int, default = 32)
    p.add_argument("--lora-dropout", type = float, default = 0.05)
    p.add_argument("--lora-vision", action = "store_true", help = "also adapt the vision tower")
    p.add_argument("--grad-ckpt", action = "store_true", help = "gradient checkpointing (small GPUs)")
    # bookkeeping
    p.add_argument("--workers", type = int, default = 8)
    p.add_argument("--log-every", type = int, default = 10)
    p.add_argument("--eval-every", type = int, default = 250)
    p.add_argument("--save-every", type = int, default = 250)
    p.add_argument("--keep-ckpts", type = int, default = 2)
    p.add_argument("--seed", type = int, default = 0)
    p.add_argument("--hub-repo", default = None, help = "private HF model repo to mirror adapters to (optional)")
    p.add_argument("--hub-prefix", default = None, help = "folder inside --hub-repo (default: out-dir name)")
    p.add_argument("--no-merge", action = "store_true", help = "skip writing merged/ at the end")
    return p.parse_args()


def load_frozen(mined: Path, rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frozen embeddings re-ordered to ``rows``; returns (txt, img, row indices that have embeddings)."""
    ids = json.loads((mined / "ids.json").read_text())
    pos = {str(x): i for i, x in enumerate(ids)}
    have = np.array([i for i, r in enumerate(rows) if r["image_id"] in pos], dtype = np.int64)
    take = np.array([pos[rows[i]["image_id"]] for i in have], dtype = np.int64)
    txt = np.load(mined / "txt_embs_fp16.npy", mmap_mode = "r")
    img = np.load(mined / "img_embs_fp16.npy", mmap_mode = "r")
    T = np.zeros((len(rows), txt.shape[1]), dtype = np.float16)
    V = np.zeros((len(rows), img.shape[1]), dtype = np.float16)
    # L2-normalise in fp32 (cosine guards and ranking assume unit rows)
    for dst, src in ((T, txt), (V, img)):
        x = np.asarray(src[take], dtype = np.float32)
        dst[have] = (x / np.maximum(np.linalg.norm(x, axis = 1, keepdims = True), 1e-6)).astype(np.float16)
    return T, V, have


def prepare_pool(args: argparse.Namespace, out: Path, rows: list[dict], device: str) -> dict:
    """Anchor split and hard pools, cached in ``hard_pool.npz`` so a resume uses identical data."""
    cache = out / "hard_pool.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle = False)
        log(f"hard pool cache hit: {cache}")
        return {k: z[k] for k in z.files} | {"stats": json.loads((out / "hard_pool_stats.json").read_text())}
    T, V, have = load_frozen(Path(args.mined_dir), rows)
    log(f"frozen embeddings for {len(have)}/{len(rows)} rows")
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(have)
    val = np.sort(perm[: args.n_val])
    rest = perm[args.n_val :]
    train = np.sort(rest[: args.n_train] if args.n_train else rest)
    t0 = time.time()
    pool_tr, st_tr = mine_hard_pool(T, V, train, pool = args.pool, max_text_cos = args.max_text_cos,
                                    max_img_cos = args.max_img_cos, device = device)
    pool_va, st_va = mine_hard_pool(T, V, val, pool = args.pool, max_text_cos = args.max_text_cos,
                                    max_img_cos = args.max_img_cos, device = device)
    stats = {"train": st_tr, "val": st_va, "sec": round(time.time() - t0, 1)}
    np.savez(cache, train = train, val = val, pool_train = pool_tr, pool_val = pool_va)
    (out / "hard_pool_stats.json").write_text(json.dumps(stats, indent = 2))
    log(f"mined hard pools in {stats['sec']} s: {stats}")
    return {"train": train, "val": val, "pool_train": pool_tr, "pool_val": pool_va, "stats": stats}


def evaluate(model, loader, w_diff) -> dict:
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(w_diff.device) for k, v in batch["inputs"].items()}
            logits = pair_logits(model, inputs, w_diff).view(batch["n_groups"], batch["group_size"])
            out += list(logits.cpu().numpy())
    model.train()
    return group_metrics(out)


def mirror(args: argparse.Namespace, out: Path, folder: Path | None) -> None:
    if not args.hub_repo:
        return
    from huggingface_hub import HfApi

    try:
        api = HfApi()
        api.create_repo(args.hub_repo, repo_type = "model", private = True, exist_ok = True)
        prefix = args.hub_prefix or out.name
        for name in ("metrics.jsonl", "config.json", "hard_pool_stats.json"):
            if (out / name).exists():
                api.upload_file(path_or_fileobj = str(out / name), path_in_repo = f"{prefix}/{name}",
                                repo_id = args.hub_repo, repo_type = "model")
        if folder is not None:
            api.upload_folder(folder_path = str(folder), path_in_repo = f"{prefix}/{folder.name}",
                              repo_id = args.hub_repo, repo_type = "model", ignore_patterns = ["trainer.pt"])
    except Exception as exc:  # a failed upload must not stop training
        log(f"hub mirror failed: {exc}")


def save_ckpt(model, opt, sched, step: int, out: Path, keep: int) -> Path:
    d = out / "ckpt" / f"step_{step:06d}"
    d.mkdir(parents = True, exist_ok = True)
    model.save_pretrained(d)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, d / "trainer.pt")
    (out / "ckpt" / "latest.txt").write_text(d.name)
    old = sorted((out / "ckpt").glob("step_*"))[:-keep] if keep > 0 else []
    for o in old:
        for f in sorted(o.rglob("*"), reverse = True):
            f.unlink() if f.is_file() else f.rmdir()
        o.rmdir()
    return d


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents = True, exist_ok = True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    cfg_path = out / "config.json"
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps(vars(args), indent = 2))

    rows = load_train_rows(zip_path = args.train_zip, tar_dir = args.train_tars)
    store = ImageStore.from_zip(args.train_zip) if args.train_zip else ImageStore.from_tars(args.train_tars)
    missing = sum(r["image_id"] not in store for r in rows)
    log(f"{len(rows)} captions, {len(store)} images, {missing} captions without an image")
    if missing:
        raise RuntimeError(f"{missing} captions have no image in the store")
    data = prepare_pool(args, out, rows, device)
    cf_path = Path(args.mined_dir) / "counterfactual_index_merged.parquet"
    twins = load_cf_twins(cf_path) if cf_path.exists() else {}
    log(f"train anchors {len(data['train'])}, val anchors {len(data['val'])}, cf twins for {len(twins)} images")

    model, processor, w_diff = load_for_training(args.model_id, device, args.lora_r, args.lora_alpha,
                                                 args.lora_dropout, args.lora_vision, args.grad_ckpt)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"LoRA trainable params {n_tr / 1e6:.2f} M")

    common = dict(rows = rows, store = store, hard_top = args.hard_top, cf_twins = twins, cf_prob = args.cf_prob,
                  n_random = args.n_random, max_side = args.max_side, seed = args.seed)
    train_ds = GroupDataset(anchors = data["train"], hard_pool = data["pool_train"], group_size = args.group_size,
                            aug_prob = args.aug_prob, **common)
    val_ds = GroupDataset(anchors = data["val"], hard_pool = data["pool_val"], group_size = args.val_group_size,
                          aug_prob = 0.0, fixed = True, **common)
    collate = GroupCollator(processor, args.instruct)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size = max(1, 32 // args.val_group_size),
                                             collate_fn = collate, num_workers = args.workers)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr = args.lr, weight_decay = args.weight_decay)
    per_step = args.groups_per_step * args.grad_accum
    steps_per_epoch = len(train_ds) // per_step
    total = args.max_steps or steps_per_epoch * args.epochs
    if steps_per_epoch == 0 or total == 0:
        raise ValueError(f"no optimizer steps: {len(train_ds)} anchors < {per_step} groups per step")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, total, args.warmup))

    step = 0
    latest = out / "ckpt" / "latest.txt"
    if latest.exists():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        d = out / "ckpt" / latest.read_text().strip()
        set_peft_model_state_dict(model, load_file(str(d / "adapter_model.safetensors")))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        state = torch.load(d / "trainer.pt", map_location = device, weights_only = False)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        step = int(state["step"])
        log(f"resumed from {d} at step {step}")

    metrics_f = (out / "metrics.jsonl").open("a")

    def record(row: dict) -> None:
        metrics_f.write(json.dumps(row) + "\n")
        metrics_f.flush()

    if step == 0:
        t0 = time.time()
        m = evaluate(model, val_loader, w_diff)
        record({"step": 0, "val": m})
        log(f"step 0 (base) val {m}  ({time.time() - t0:.0f} s)")
    log(f"{total} optimizer steps ({steps_per_epoch}/epoch), {per_step} groups x {args.group_size} images per step")

    model.train()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_log, run = time.time(), []
    while step < total:
        epoch = step // steps_per_epoch
        within = step % steps_per_epoch
        perm = np.random.default_rng(args.seed + epoch).permutation(len(train_ds))
        idx = perm[within * per_step : steps_per_epoch * per_step].tolist()
        train_ds.epoch = epoch
        loader = torch.utils.data.DataLoader(train_ds, batch_size = args.groups_per_step, sampler = idx,
                                             collate_fn = collate, num_workers = args.workers,
                                             prefetch_factor = 4 if args.workers else None, drop_last = True)
        for micro, batch in enumerate(loader):
            inputs = {k: v.to(device, non_blocking = True) for k, v in batch["inputs"].items()}
            logits = pair_logits(model, inputs, w_diff)
            loss, parts = group_loss(logits, batch["n_groups"], batch["group_size"], args.tau, args.bce_weight)
            (loss / args.grad_accum).backward()
            run.append(parts)
            if (micro + 1) % args.grad_accum:
                continue
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none = True)
            step += 1
            if step % args.log_every == 0 or step == total:
                mean = {k: round(float(np.mean([r[k] for r in run])), 4) for k in run[0]}
                dt = (time.time() - t_log) / len(run) * args.grad_accum
                vram = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
                row = {"step": step, "epoch": epoch, "lr": sched.get_last_lr()[0], "gnorm": round(gnorm, 3),
                       "s_per_step": round(dt, 3), "vram_gb": round(vram, 1), **mean}
                record(row)
                eta = (total - step) * dt / 3600
                log(f"step {step}/{total} loss {mean['loss']:.4f} acc {mean['acc']:.3f} margin {mean['margin']:.2f} "
                    f"lr {row['lr']:.2e} {dt:.2f} s/step vram {vram:.1f} GB eta {eta:.2f} h")
                t_log, run = time.time(), []
            if step % args.eval_every == 0 or step == total:
                m = evaluate(model, val_loader, w_diff)
                record({"step": step, "val": m})
                log(f"step {step} val {m}")
            if step % args.save_every == 0 or step == total:
                d = save_ckpt(model, opt, sched, step, out, args.keep_ckpts)
                mirror(args, out, d)
            if step >= total:
                break
    metrics_f.close()

    final = out / "adapter_final"
    model.save_pretrained(final)
    mirror(args, out, final)
    log(f"saved {final}")
    if not args.no_merge:
        merged = save_merged(model, args.model_id, out / "merged")
        log(f"saved merged model {merged}")


if __name__ == "__main__":
    main()
