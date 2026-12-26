"""Prefix-cached Qwen3-VL pointwise reranking (M5): same logits as ``QwenVLReranker``, fewer LM tokens.

The M3 prompt is ``[system | instruct | query] [image] [assistant header]``. For one query, every candidate shares
the first part, so it runs through the LM once and its KV cache is broadcast over the K candidates. Only the image
and the few closing tokens are recomputed per pair. Right padding is safe: attention is causal, so a pad token can
never influence the last real token that is read out.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from PIL import Image

from src.rerank.qwen_reranker import QwenVLReranker, _coerce_rgb_image, _sigmoid, resize_for_qwen3


def build_query_batch(rr: QwenVLReranker, caption: str, images: Sequence[Any]) -> dict[str, torch.Tensor]:
    """CPU-side tensors for one query and its candidate images (safe in DataLoader workers).

    Returns ``prefix_ids [P]``, right-padded ``suffix_ids [K, S]``, ``last [K]`` (index of the last real suffix
    token), ``pixel_values`` and ``image_grid_thw``.
    """
    if not images:
        raise ValueError("images must be non-empty.")
    if rr.processor is None:
        from transformers import AutoProcessor

        rr.processor = AutoProcessor.from_pretrained(rr.model_id, padding_side="left")
    proc = rr.processor
    ims = [resize_for_qwen3(_coerce_rgb_image(im), max_side=rr.max_side, upscale=rr.upscale) for im in images]
    text = proc.apply_chat_template(rr.build_messages(caption, ims[0]), tokenize=False, add_generation_prompt=True)
    out = proc(text=[text] * len(ims), images=ims, padding=False)
    rows = [list(r) for r in out["input_ids"]]
    start = proc.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    p = rows[0].index(start)
    if p == 0 or any(r[:p] != rows[0][:p] or r[p] != start for r in rows):
        raise RuntimeError("candidates do not share the text prefix; prompt layout changed?")
    suffix = [r[p:] for r in rows]
    s = max(map(len, suffix))
    pad = proc.tokenizer.pad_token_id
    as_t = lambda x: torch.as_tensor(x) if not isinstance(x, (list, tuple)) else torch.cat(  # noqa: E731
        [torch.as_tensor(v) for v in x])
    return {
        "prefix_ids": torch.tensor(rows[0][:p]),
        "suffix_ids": torch.tensor([x + [pad] * (s - len(x)) for x in suffix]),
        "last": torch.tensor([len(x) - 1 for x in suffix]),
        "pixel_values": as_t(out["pixel_values"]),
        "image_grid_thw": as_t(out["image_grid_thw"]).reshape(-1, 3),
    }


def suffix_position_ids(suffix_len: int, prefix_len: int, grids: torch.Tensor, merge: int) -> torch.Tensor:
    """M-RoPE ``[3, K, S]`` positions of ``<vision_start> image <vision_end> ...`` placed after the text prefix.

    Matches ``Qwen3VLModel.get_rope_index`` for one image: text advances all three axes by 1, the image holds ``t``
    fixed and spans ``h``/``w``, and text after the image resumes at ``max(position) + 1``.
    """
    k = grids.shape[0]
    pos = torch.zeros(3, k, suffix_len, dtype=torch.long)
    for i, (_, gh, gw) in enumerate(grids.tolist()):
        h, w = gh // merge, gw // merge
        n = h * w
        base = prefix_len + 1  # one <|vision_start|> token first
        pos[:, i, 0] = prefix_len
        pos[0, i, 1 : 1 + n] = base
        pos[1, i, 1 : 1 + n] = base + torch.arange(h).repeat_interleave(w)
        pos[2, i, 1 : 1 + n] = base + torch.arange(w).repeat(h)
        rest = suffix_len - 1 - n
        pos[:, i, 1 + n :] = base + max(h, w) + torch.arange(rest)
    return pos


def plan_chunks(lengths: Sequence[int], prefix_len: int, max_tokens: int, ratio: float = 0.7,
                min_size: int = 6) -> list[list[int]]:
    """Group candidate indices into forwards of similar length, so little is spent on padding.

    Gallery images range from 45 to ~580 tokens; padding a query's 50 candidates to the longest wastes ~60%.
    Sorted by length, a chunk closes when it would exceed ``max_tokens`` (KV + suffix, padded) or, once it holds
    ``min_size`` rows, when the next candidate is shorter than ``ratio`` times the longest row.
    """
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    chunks: list[list[int]] = []
    for i in order:
        cur = chunks[-1] if chunks else None
        if cur is not None:
            longest = lengths[cur[0]]
            fits = (len(cur) + 1) * (prefix_len + longest) <= max_tokens
            if fits and (len(cur) < min_size or lengths[i] >= ratio * longest):
                cur.append(i)
                continue
        chunks.append([i])
    return chunks


@torch.inference_mode()
def score_query_batch(rr: QwenVLReranker, batch: dict[str, torch.Tensor], max_tokens: int = 13000) -> list[dict[str, Any]]:
    """Score one query's candidates from :func:`build_query_batch`; one score dict per candidate, in order."""
    from transformers import DynamicCache

    rr.load()
    dev, model = rr.device, rr.backbone
    merge = model.config.vision_config.spatial_merge_size
    prefix = batch["prefix_ids"].to(dev)[None]
    p = prefix.shape[1]
    ppos = torch.arange(p, device=dev).view(1, 1, -1).expand(3, 1, -1)
    cache = DynamicCache()
    model.language_model(inputs_embeds=model.get_input_embeddings()(prefix), position_ids=ppos,
                         past_key_values=cache, use_cache=True)
    prefix_kv = [(layer.keys, layer.values) for layer in cache.layers]

    grids = batch["image_grid_thw"]
    pixels = torch.split(batch["pixel_values"], grids.prod(-1).tolist())
    vals = torch.full((grids.shape[0], 2), float("nan"))
    lengths = (batch["last"] + 1).tolist()
    for idx in plan_chunks(lengths, p, max_tokens):
        n, sel = len(idx), torch.tensor(idx)
        kv = DynamicCache()
        for li, (key, val) in enumerate(prefix_kv):
            kv.update(key.expand(n, -1, -1, -1), val.expand(n, -1, -1, -1), li)
        last = batch["last"][sel]
        s = int(last.max()) + 1
        out = model(
            input_ids=batch["suffix_ids"][sel, :s].to(dev, non_blocking=True),
            attention_mask=torch.ones(n, p + s, dtype=torch.long, device=dev),
            position_ids=suffix_position_ids(s, p, grids[sel], merge).to(dev, non_blocking=True),
            past_key_values=kv,
            pixel_values=torch.cat([pixels[i] for i in idx]).to(dev, non_blocking=True),
            image_grid_thw=grids[sel].to(dev),
            use_cache=True,
        ).last_hidden_state
        h = out[torch.arange(n, device=dev), last.to(dev)].float()
        vals[sel] = torch.stack([h @ rr.w_yes, h @ rr.w_no], dim=1).cpu()
    if not torch.isfinite(vals).all():
        raise FloatingPointError("non-finite reranker logits (dtype overflow?)")
    return [{"logit": y - n, "prob": _sigmoid(y - n), "yes_logit": y, "no_logit": n, "model_id": rr.model_id}
            for y, n in vals.tolist()]


def score_query(rr: QwenVLReranker, caption: str, images: Sequence[Image.Image | bytes | str]) -> list[dict[str, Any]]:
    """Convenience wrapper: preprocess and score one query."""
    return score_query_batch(rr, build_query_batch(rr, caption, images))
