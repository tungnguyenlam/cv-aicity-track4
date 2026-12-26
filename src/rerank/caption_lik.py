"""Reverse scoring for a second look: ``log p(caption | image)`` under a captioning VLM (Qwen3-VL-Instruct).

The reranker answers "does this image match?" with one yes/no token. Here the model reads the image and we sum the
log-probability it gives to every token of the query caption, so a wrong colour or object costs probability exactly at
that word. For text-to-image ranking the prior ``log p(caption)`` is the same for all candidates of a query, so it
cancels in the ranking and no text-only pass is needed (it would matter for image-to-text).

Per-token values are kept (``tok``): tokens that do not depend on the image are constant across candidates.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from src.rerank.prefix_reranker import plan_chunks
from src.rerank.qwen_reranker import _coerce_rgb_image, _resolve_device, _resolve_dtype, resize_for_qwen3

PROMPT = "Describe this image."


class CaptionLikelihood:
    def __init__(self, model_id: str, dtype: str | torch.dtype = "bfloat16", device: str | torch.device | None = None,
                 max_side: int = 768, upscale: bool = False, prompt: str = PROMPT) -> None:
        self.model_id, self.max_side, self.upscale, self.prompt = model_id, max_side, upscale, prompt
        self.device = _resolve_device(device)
        self.dtype = _resolve_dtype(dtype, self.device)
        self.processor: Any = None
        self.lm: Any = None

    def _load_processor(self) -> Any:
        if self.processor is None:
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(self.model_id)
        return self.processor

    def load(self) -> None:
        if self.lm is not None:
            return
        from transformers import Qwen3VLForConditionalGeneration

        self._load_processor()
        lm, info = Qwen3VLForConditionalGeneration.from_pretrained(self.model_id, dtype=self.dtype, output_loading_info=True)
        if info["missing_keys"]:
            raise RuntimeError(f"weights not loaded from {self.model_id}: {list(info['missing_keys'])[:3]} ...")
        self.lm = lm.to(self.device).eval()

    def build(self, caption: str, images: Sequence[Any]) -> dict[str, torch.Tensor]:
        """CPU-side tensors for one query (safe in DataLoader workers): right-padded ``ids``, prompt lengths, pixels."""
        proc = self._load_processor()
        ims = [resize_for_qwen3(_coerce_rgb_image(im), self.max_side, self.upscale) for im in images]
        msg = [{"role": "user", "content": [{"type": "image", "image": ims[0]}, {"type": "text", "text": self.prompt}]}]
        text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        out = proc(text=[text] * len(ims), images=ims, padding=False)
        cap = proc.tokenizer(caption.strip(), add_special_tokens=False)["input_ids"]
        rows = [list(r) + cap for r in out["input_ids"]]
        s, pad = max(map(len, rows)), proc.tokenizer.pad_token_id
        as_t = lambda x: torch.as_tensor(x) if not isinstance(x, (list, tuple)) else torch.cat(  # noqa: E731
            [torch.as_tensor(v) for v in x])
        return {
            "ids": torch.tensor([r + [pad] * (s - len(r)) for r in rows]),
            "len": torch.tensor([len(r) for r in rows]),
            "cap": torch.tensor(cap),
            "pixel_values": as_t(out["pixel_values"]),
            "image_grid_thw": as_t(out["image_grid_thw"]).reshape(-1, 3),
        }

    @torch.inference_mode()
    def score(self, batch: dict[str, torch.Tensor], max_tokens: int = 13000) -> list[dict[str, Any]]:
        self.load()
        dev, cap = self.device, batch["cap"].to(self.device)
        t, grids = len(cap), batch["image_grid_thw"]
        pixels = torch.split(batch["pixel_values"], grids.prod(-1).tolist())
        lengths = batch["len"].tolist()
        vals = torch.full((len(lengths), t), float("nan"))
        for idx in plan_chunks(lengths, 0, max_tokens):
            sel = torch.tensor(idx)
            s = int(batch["len"][sel].max())
            ids = batch["ids"][sel, :s].to(dev)
            mask = (torch.arange(s)[None] < batch["len"][sel][:, None]).long().to(dev)
            h = self.lm.model(input_ids=ids, attention_mask=mask, image_grid_thw=grids[sel].to(dev),
                              pixel_values=torch.cat([pixels[i] for i in idx]).to(dev)).last_hidden_state
            for r, i in enumerate(idx):  # one row at a time: T x vocab logits
                e = lengths[i]
                lp = self.lm.lm_head(h[r, e - t - 1 : e - 1]).float().log_softmax(-1)
                vals[i] = lp.gather(1, cap[:, None])[:, 0].cpu()
        if not torch.isfinite(vals).all():
            raise FloatingPointError("non-finite caption log-probabilities")
        return [{"logit": float(v.sum()), "prob": float(v.mean().exp()), "model_id": self.model_id,
                 "tok": [round(x, 3) for x in v.tolist()]} for v in vals]
