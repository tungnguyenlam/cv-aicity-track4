"""Listwise reranking: one prompt shows the query and N candidate images; Qwen3-VL-2B-Instruct picks one.

No text is generated: the score is the next-token distribution over the digits ``1..N``. Each query is
asked N times with the candidates cyclically rotated, so every image appears once at every position; an
image's score is its mean log-probability over the rotations (position-bias debiasing).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.rerank.aspect import _load_image
from src.rerank.query_parse import chat_inputs

LISTWISE_SYSTEM = "You compare surveillance images against a description of a person and pick the best match."
LISTWISE_QUESTION = (
    "Which image shows the described person, with the same appearance, doing the described action in the "
    "described scene? Answer with the image number only."
)


def rotations(n: int) -> list[list[int]]:
    """The n cyclic rotations of ``range(n)``; rotation r shows candidate ``(r + p) % n`` at position p."""
    return [[(r + p) % n for p in range(n)] for r in range(n)]


def aggregate_rotations(logprobs: np.ndarray, rots: Sequence[Sequence[int]]) -> np.ndarray:
    """Mean log-probability per candidate. ``logprobs[r, p]`` is the log-prob of position p in rotation r."""
    n = logprobs.shape[1]
    total = np.zeros(n, dtype=np.float64)
    count = np.zeros(n, dtype=np.float64)
    for r, rot in enumerate(rots):
        for p, cand in enumerate(rot):
            total[cand] += logprobs[r, p]
            count[cand] += 1
    return total / np.maximum(count, 1)


class ListwiseRanker:
    """Score N candidates for one caption with N rotated prompts in a single batched forward."""

    def __init__(self, model: Any, processor: Any) -> None:
        self.model = model
        self.processor = processor
        tok = processor.tokenizer
        self.digit_ids: list[int] = []
        for d in range(1, 10):
            ids = tok.encode(str(d), add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"digit {d} is not a single token: {ids}")
            self.digit_ids.append(ids[0])

    def build_messages(self, caption: str, images: Sequence[Image.Image]) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = [
            {"type": "text", "text": f"Description: {caption}\n\nThere are {len(images)} images."}
        ]
        for i, im in enumerate(images, start=1):
            content.append({"type": "text", "text": f"\nImage {i}:"})
            content.append({"type": "image", "image": im})
        content.append({"type": "text", "text": "\n" + LISTWISE_QUESTION})
        return [
            {"role": "system", "content": [{"type": "text", "text": LISTWISE_SYSTEM}]},
            {"role": "user", "content": content},
        ]

    @torch.no_grad()
    def position_logprobs(self, caption: str, image_lists: Sequence[Sequence[Image.Image]]) -> np.ndarray:
        """``(len(image_lists), N)`` log-probabilities of answering ``1..N`` for each image list."""
        n = len(image_lists[0])
        if not 2 <= n <= 9:
            raise ValueError(f"listwise needs 2..9 candidates, got {n}")
        inputs = chat_inputs(self.processor, [self.build_messages(caption, ims) for ims in image_lists]).to(
            self.model.device
        )
        logits = self.model(**inputs, logits_to_keep=1).logits[:, -1].float()
        digit = logits[:, self.digit_ids[:n]]
        return torch.log_softmax(digit, dim=-1).cpu().numpy()

    def score(self, caption: str, images: Sequence[Image.Image]) -> np.ndarray:
        """Debiased per-candidate score (mean log-prob over all cyclic rotations), in input order."""
        rots = rotations(len(images))
        lp = self.position_logprobs(caption, [[images[c] for c in rot] for rot in rots])
        return aggregate_rotations(lp, rots)


class ListwiseCache:
    """JSONL cache: one row per query with the scored candidate ids and their scores."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.rows: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[str(row["query_id"])] = row

    def __len__(self) -> int:
        return len(self.rows)

    def lookup(self, query_id: str, ids: Sequence[str]) -> dict[str, float] | None:
        """Scores for exactly this candidate set, or ``None`` (a different top-n must be rescored)."""
        row = self.rows.get(str(query_id))
        if row is None or set(row["ids"]) != set(map(str, ids)):
            return None
        return dict(zip(row["ids"], row["scores"]))

    def put(self, query_id: str, ids: Sequence[str], scores: Sequence[float]) -> None:
        row = {"query_id": str(query_id), "ids": [str(i) for i in ids], "scores": [float(s) for s in scores]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        self.rows[row["query_id"]] = row


def run_listwise(
    ranker: ListwiseRanker,
    queries: Sequence[Mapping[str, Any]],
    order: np.ndarray,
    n: int,
    cache: ListwiseCache,
    resolver: Callable[[str], Any],
    max_side: int = 384,
    workers: int = 8,
    log_every: int = 50,
) -> dict[str, Any]:
    """Listwise-score the first ``n`` candidates of ``order`` (positions into ``q['ids']``) for every query."""
    todo = []
    for i, q in enumerate(queries):
        ids = [str(q["ids"][j]) for j in order[i, :n]]
        if cache.lookup(q["query_id"], ids) is None:
            todo.append((q, ids))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for b, (q, ids) in enumerate(todo):
            images = list(pool.map(lambda g: _load_image(resolver, g, max_side), ids))
            cache.put(q["query_id"], ids, ranker.score(q["caption"], images).tolist())
            if b % log_every == 0 or b + 1 == len(todo):
                rate = (b + 1) / max(time.time() - t0, 1e-6)
                print(f"[listwise] {b + 1}/{len(todo)} queries  {rate:.2f} q/s", flush=True)
    sec = time.time() - t0
    return {"new_queries": len(todo), "sec": round(sec, 1), "s_per_query": round(sec / max(len(todo), 1), 3)}


def listwise_matrix(queries: Sequence[Mapping[str, Any]], order: np.ndarray, n: int, cache: ListwiseCache) -> np.ndarray:
    """``(Q, K)`` matrix with listwise scores at the top-n positions of ``order`` and NaN elsewhere."""
    out = np.full(order.shape, np.nan, dtype=np.float64)
    for i, q in enumerate(queries):
        ids = [str(q["ids"][j]) for j in order[i, :n]]
        scores = cache.lookup(q["query_id"], ids)
        if scores is None:
            raise KeyError(f"query {q['query_id']}: top-{n} not listwise-scored; run run_listwise first")
        for j in order[i, :n]:
            out[i, j] = scores[str(q["ids"][j])]
    return out
