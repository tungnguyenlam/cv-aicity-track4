"""Aspect-specific pointwise reranking with Qwen3-VL-Reranker-2B (batched, resumable).

Each aspect is a separate JSONL ``RerankScoreCache`` (same format as the M3 caches), so the existing
full-caption cache is reused as aspect ``full`` without any key change.

Prompts (``<Instruct>`` + ``<Query>`` + one image, yes/no head, as in ``QwenVLReranker``):
  - ``full``: the raw caption (M3).
  - ``app``:  the parsed appearance phrase; the instruct says to ignore the action.
  - ``act``:  ``Person: <appearance>  Action: <action>`` so the action is tied to the described person.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
from PIL import Image

from src.rerank.qwen_reranker import (
    DEFAULT_RERANK_INSTRUCT,
    QwenVLReranker,
    RerankScoreCache,
    _coerce_rgb_image,
    resize_for_qwen3,
)
from src.rerank.query_parse import chat_inputs

ASPECT_INSTRUCTS = {
    "full": DEFAULT_RERANK_INSTRUCT,
    "app": (
        "Retrieve the image of the person whose appearance (gender, age, hair, clothing colors, accessories, "
        "carried objects) matches the query. Ignore what the person is doing."
    ),
    "act": (
        "Retrieve the image in which the described person is doing exactly the action in the query, "
        "including any fall, fight, accident or other abnormal event."
    ),
}


def aspect_query(aspect: str, caption: str, parse: Mapping[str, Any] | None) -> str:
    """Query text for one aspect; ``full`` uses the caption, the others need a parse row."""
    if aspect == "full":
        return caption
    if parse is None:
        raise KeyError(f"aspect {aspect!r} needs a query parse")
    if aspect == "app":
        return str(parse["appearance"])
    if aspect == "act":
        return f"Person: {parse['appearance']}\nAction: {parse['action']}"
    raise ValueError(f"unknown aspect {aspect!r}; expected one of {sorted(ASPECT_INSTRUCTS)}")


class BatchedPointwiseScorer:
    """Left-padded batch scoring on a loaded ``QwenVLReranker`` (same prompt and yes/no head as ``score_pair``)."""

    def __init__(self, reranker: QwenVLReranker) -> None:
        reranker.load()
        self.rr = reranker

    def build_messages(self, query: str, image: Image.Image, instruct: str) -> list[dict[str, Any]]:
        old = self.rr.instruct
        self.rr.instruct = instruct
        try:
            return self.rr.build_messages(query, image)
        finally:
            self.rr.instruct = old

    @torch.no_grad()
    def score_batch(self, queries: Sequence[str], images: Sequence[Image.Image], instruct: str) -> list[float]:
        """Return ``yes_logit - no_logit`` for each ``(query, image)`` pair; images are already resized RGB."""
        msgs = [self.build_messages(q, im, instruct) for q, im in zip(queries, images)]
        dev = str(self.rr.device)
        inputs = chat_inputs(self.rr.processor, msgs, device = dev if dev.startswith("cuda") else None).to(dev)
        hidden = self.rr.backbone(**inputs).last_hidden_state[:, -1].float()
        logits = (hidden @ self.rr.w_yes - hidden @ self.rr.w_no).tolist()
        return [x if math.isfinite(x) else 0.0 for x in logits]


def _load_image(resolver: Callable[[str], Any], gid: str, max_side: int) -> Image.Image:
    return resize_for_qwen3(_coerce_rgb_image(resolver(gid)), max_side=max_side)


def score_aspect(
    scorer: BatchedPointwiseScorer,
    queries: Sequence[Mapping[str, Any]],
    aspect: str,
    cache: RerankScoreCache,
    resolver: Callable[[str], Any],
    parses: Mapping[str, Mapping[str, Any]] | None = None,
    k: int | None = None,
    batch_size: int = 16,
    max_side: int = 384,
    workers: int = 8,
    log_every: int = 50,
    instruct: str | None = None,
) -> dict[str, Any]:
    """Score the top-``k`` candidates of every query for one aspect; pairs already in ``cache`` are skipped.

    ``instruct`` overrides the aspect's default ``<Instruct>`` text (use a separate cache per instruct).
    """
    instruct = instruct if instruct is not None else ASPECT_INSTRUCTS[aspect]
    todo: list[tuple[str, str, str]] = []
    for q in queries:
        qid = str(q["query_id"])
        text = aspect_query(aspect, q["caption"], (parses or {}).get(qid))
        for gid in q["ids"][:k]:
            if not cache.has(qid, gid):
                todo.append((qid, str(gid), text))
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Load the next batch's images while the GPU scores the current one.
        pending = pool.map(lambda g: _load_image(resolver, g, max_side), [g for _, g, _ in batches[0]]) if batches else None
        for b, batch in enumerate(batches):
            images = list(pending)
            if b + 1 < len(batches):
                pending = pool.map(lambda g: _load_image(resolver, g, max_side), [g for _, g, _ in batches[b + 1]])
            logits = scorer.score_batch([t for _, _, t in batch], images, instruct)
            for (qid, gid, _), logit in zip(batch, logits):
                cache.put(qid, gid, logit=logit, model_id=f"{scorer.rr.model_id}:{aspect}")
            if b % log_every == 0 or b + 1 == len(batches):
                done = min((b + 1) * batch_size, len(todo))
                rate = done / max(time.time() - t0, 1e-6)
                print(f"[{aspect}] {done}/{len(todo)} pairs  {rate:.1f} pairs/s", flush=True)
    sec = time.time() - t0
    return {"aspect": aspect, "new_pairs": len(todo), "sec": round(sec, 1),
            "ms_per_pair": round(1000 * sec / max(len(todo), 1), 1)}
