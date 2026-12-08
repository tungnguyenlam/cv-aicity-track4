"""Long-query handling for SigLIP2 64-token text encoders."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

VALID_LONG_QUERY_MODES = (
    "standard_64",
    "sliding_head_tail",
    "sentence_window_score_mean_max",
)


def split_sentences(text: str) -> list[str]:
    """Split text into non-empty stripped sentences, falling back to [text.strip()]."""
    stripped = text.strip()
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", stripped) if s.strip()]
    return parts if parts else [stripped]


def build_sentence_windows(text: str, tokenizer: Any, max_len: int = 64) -> list[str]:
    """Pack consecutive sentences into token-budgeted windows of at most ``max_len`` tokens."""
    if max_len <= 0:
        raise ValueError(f"max_len must be positive, got {max_len}.")

    sents = split_sentences(text)
    windows: list[str] = []
    cur = ""
    for sent in sents:
        cand = f"{cur} {sent}".strip() if cur else sent
        if len(tokenizer.encode(cand, add_special_tokens=True)) <= max_len:
            cur = cand
        else:
            if cur:
                windows.append(cur)
            cur = sent
    if cur:
        windows.append(cur)
    return windows if windows else [text.strip()]


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D array in float32."""
    x32 = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x32, axis=-1, keepdims=True)
    return x32 / np.maximum(norms, 1e-8)


def _validate_encode_output(embs: np.ndarray, expected_rows: int) -> np.ndarray:
    """Convert encoder outputs to float32 and verify shape."""
    arr = np.asarray(embs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != expected_rows:
        raise ValueError(
            f"encode_fn returned shape {arr.shape}, expected ({expected_rows}, D)."
        )
    return arr


def compute_long_query_sims(
    captions: Sequence[str],
    img_embs: np.ndarray,
    tokenizer: Any,
    encode_fn: Callable[[list[str]], np.ndarray],
    mode: str = "sentence_window_score_mean_max",
    mean_weight: float = 0.7,
    head_weight: float = 0.75,
    max_len: int = 64,
) -> np.ndarray:
    """Compute query-to-gallery similarities with optional long-query handling.

    Modes:
        - ``"standard_64"``: single forward pass over ``captions`` (truncated by encoder).
        - ``"sliding_head_tail"``: for queries exceeding ``max_len`` tokens, L2-normalized
          embedding fusion ``head_weight * emb_head + (1 - head_weight) * emb_tail``.
        - ``"sentence_window_score_mean_max"``: for queries exceeding ``max_len`` tokens,
          score-level fusion ``mean_weight * mean(win_sims) + (1 - mean_weight) * max(win_sims)``.
    """
    if mode not in VALID_LONG_QUERY_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_LONG_QUERY_MODES}.")
    if max_len <= 1:
        raise ValueError(f"max_len must be > 1, got {max_len}.")
    if not 0.0 <= mean_weight <= 1.0:
        raise ValueError(f"mean_weight must be in [0, 1], got {mean_weight}.")
    if not 0.0 <= head_weight <= 1.0:
        raise ValueError(f"head_weight must be in [0, 1], got {head_weight}.")

    img_f32 = np.asarray(img_embs, dtype=np.float32)
    if img_f32.ndim != 2 or img_f32.shape[0] == 0:
        raise ValueError(f"img_embs must be non-empty 2D, got shape {img_f32.shape}.")

    cap_list = [str(c) for c in captions]
    if not cap_list:
        return np.empty((0, img_f32.shape[0]), dtype=np.float32)

    emb_head = _validate_encode_output(encode_fn(cap_list), len(cap_list))
    if emb_head.shape[1] != img_f32.shape[1]:
        raise ValueError(
            f"Embedding dim mismatch: text {emb_head.shape[1]} != image {img_f32.shape[1]}."
        )

    if mode == "standard_64":
        return (emb_head @ img_f32.T).astype(np.float32, copy=False)

    tok_lens = np.array(
        [len(tokenizer.encode(c, add_special_tokens=True)) for c in cap_list],
        dtype=np.int64,
    )
    trunc_pos = np.where(tok_lens > max_len)[0].tolist()

    if mode == "sliding_head_tail":
        if not trunc_pos:
            return (emb_head @ img_f32.T).astype(np.float32, copy=False)

        tail_budget = max_len - 1
        tail_texts: list[str] = []
        for idx in trunc_pos:
            raw_ids = tokenizer.encode(cap_list[idx], add_special_tokens=False)
            tail_ids = raw_ids[-tail_budget:]
            tail_texts.append(tokenizer.decode(tail_ids, skip_special_tokens=True))

        emb_tail = _validate_encode_output(encode_fn(tail_texts), len(tail_texts))
        fused = emb_head.copy()
        fused[trunc_pos] = _normalize_rows(
            head_weight * emb_head[trunc_pos] + (1.0 - head_weight) * emb_tail
        )
        return (fused @ img_f32.T).astype(np.float32, copy=False)

    # mode == "sentence_window_score_mean_max"
    sw_sims = (emb_head @ img_f32.T).astype(np.float32)
    if not trunc_pos:
        return sw_sims

    win_texts: list[str] = []
    win_slices: list[tuple[int, int]] = []
    for idx in trunc_pos:
        ws = build_sentence_windows(cap_list[idx], tokenizer, max_len=max_len)
        start = len(win_texts)
        win_texts.extend(ws)
        win_slices.append((start, len(win_texts)))

    if win_texts:
        emb_wins = _validate_encode_output(encode_fn(win_texts), len(win_texts))
        all_win_sims = emb_wins @ img_f32.T
        for pos, (start, end) in zip(trunc_pos, win_slices):
            block = all_win_sims[start:end]
            sw_sims[pos] = mean_weight * block.mean(axis=0) + (1.0 - mean_weight) * block.max(axis=0)

    return sw_sims
