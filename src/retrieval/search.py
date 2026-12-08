"""Memory-safe chunked FP32 search and candidates_topK.json builder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _sort_topk_desc(scores: np.ndarray, indices: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Select and deterministically sort top-k entries per row (score desc, index asc)."""
    n_q = scores.shape[0]
    out_scores = np.empty((n_q, k), dtype=np.float32)
    out_indices = np.empty((n_q, k), dtype=np.int64)
    for qi in range(n_q):
        order = np.lexsort((indices[qi], -scores[qi]))[:k]
        out_scores[qi] = scores[qi, order]
        out_indices[qi] = indices[qi, order]
    return out_scores, out_indices


def chunked_topk_search(
    query_embs: np.ndarray,
    gallery_embs: np.ndarray,
    top_k: int = 12,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact top-k similarities via chunked FP32 matmul on FP16/FP32 inputs.

    Returns:
        ``(topk_scores, topk_indices)`` of shapes ``[N_q, k]`` with dtypes
        ``float32`` and ``int64``, sorted descending by score (ties broken by
        smaller gallery index).
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    if query_embs.ndim != 2 or gallery_embs.ndim != 2:
        raise ValueError(
            f"Expected 2D embeddings, got query {query_embs.shape} and gallery {gallery_embs.shape}."
        )
    n_q, d_q = query_embs.shape
    n_g, d_g = gallery_embs.shape
    if n_q == 0 or n_g == 0:
        raise ValueError(f"Embeddings must be non-empty, got N_q={n_q}, N_g={n_g}.")
    if d_q != d_g:
        raise ValueError(f"Embedding dimension mismatch: {d_q} != {d_g}.")

    k = min(top_k, n_g)
    topk_scores = np.empty((n_q, k), dtype=np.float32)
    topk_indices = np.empty((n_q, k), dtype=np.int64)

    for q0 in range(0, n_q, chunk_size):
        q1 = min(q0 + chunk_size, n_q)
        q_chunk = np.asarray(query_embs[q0:q1], dtype=np.float32)

        acc_scores: np.ndarray | None = None
        acc_indices: np.ndarray | None = None

        for g0 in range(0, n_g, chunk_size):
            g1 = min(g0 + chunk_size, n_g)
            g_chunk = np.asarray(gallery_embs[g0:g1], dtype=np.float32)
            block_sims = q_chunk @ g_chunk.T

            local_k = min(k, g1 - g0)
            if local_k < (g1 - g0):
                part_idx = np.argpartition(-block_sims, local_k - 1, axis=1)[:, :local_k]
                part_scores = np.take_along_axis(block_sims, part_idx, axis=1)
            else:
                part_idx = np.tile(np.arange(g1 - g0, dtype=np.int64), (q1 - q0, 1))
                part_scores = block_sims

            local_indices = part_idx + g0
            if acc_scores is None:
                acc_scores, acc_indices = _sort_topk_desc(part_scores, local_indices, local_k)
            else:
                merged_scores = np.concatenate([acc_scores, part_scores], axis=1)
                merged_indices = np.concatenate([acc_indices, local_indices], axis=1)
                acc_scores, acc_indices = _sort_topk_desc(
                    merged_scores, merged_indices, min(k, merged_scores.shape[1])
                )

        assert acc_scores is not None and acc_indices is not None
        topk_scores[q0:q1] = acc_scores
        topk_indices[q0:q1] = acc_indices

    return topk_scores, topk_indices


def _extract_topk_from_input(
    sims_or_topk: np.ndarray | tuple[np.ndarray, np.ndarray],
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize either a [N_q, N_g] matrix or (scores, indices) tuple to sorted top-k."""
    if isinstance(sims_or_topk, tuple):
        if len(sims_or_topk) != 2:
            raise ValueError(f"Expected 2-tuple (scores, indices), got length {len(sims_or_topk)}.")
        a, b = np.asarray(sims_or_topk[0]), np.asarray(sims_or_topk[1])
        if np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.integer):
            scores_arr, idx_arr = a.astype(np.float32, copy=False), b.astype(np.int64, copy=False)
        elif np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.floating):
            idx_arr, scores_arr = a.astype(np.int64, copy=False), b.astype(np.float32, copy=False)
        else:
            raise TypeError(
                f"Expected one float score array and one int index array, got {a.dtype} and {b.dtype}."
            )
        if scores_arr.ndim != 2 or idx_arr.shape != scores_arr.shape:
            raise ValueError(
                f"Top-k arrays must be matching 2D shapes, got {scores_arr.shape} and {idx_arr.shape}."
            )
        k = min(top_k, scores_arr.shape[1])
        return _sort_topk_desc(scores_arr, idx_arr, k)

    sims = np.asarray(sims_or_topk, dtype=np.float32)
    if sims.ndim != 2 or sims.shape[0] == 0 or sims.shape[1] == 0:
        raise ValueError(f"sims must be non-empty 2D, got shape {sims.shape}.")
    if np.isnan(sims).any():
        raise ValueError("sims contains NaN values.")

    n_q, n_g = sims.shape
    k = min(top_k, n_g)
    if k < n_g:
        part_idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        part_scores = np.take_along_axis(sims, part_idx, axis=1)
    else:
        part_idx = np.tile(np.arange(n_g, dtype=np.int64), (n_q, 1))
        part_scores = sims
    return _sort_topk_desc(part_scores, part_idx, k)


def build_candidates_records(
    sims_or_topk: np.ndarray | tuple[np.ndarray, np.ndarray],
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
    tok_lens: Sequence[int] | np.ndarray | None = None,
    subspace_disagree: Sequence[float] | np.ndarray | None = None,
    top_k: int = 12,
    max_tok_len: int = 64,
) -> list[dict[str, Any]]:
    """Build Stage-1 candidate records matching the ``candidates_topK.json`` contract."""
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    topk_scores, topk_indices = _extract_topk_from_input(sims_or_topk, top_k=top_k)
    n_q, k = topk_scores.shape
    n_g = len(gallery_ids)

    if len(query_ids) != n_q:
        raise ValueError(f"query_ids length {len(query_ids)} != N_q {n_q}.")
    if n_g == 0 or np.any((topk_indices < 0) | (topk_indices >= n_g)):
        raise ValueError(f"Candidate gallery indices out of range [0, {n_g}).")
    if tok_lens is not None and len(tok_lens) != n_q:
        raise ValueError(f"tok_lens length {len(tok_lens)} != N_q {n_q}.")
    if subspace_disagree is not None and len(subspace_disagree) != n_q:
        raise ValueError(
            f"subspace_disagree length {len(subspace_disagree)} != N_q {n_q}."
        )

    records: list[dict[str, Any]] = []
    for qi in range(n_q):
        margin = float(topk_scores[qi, 0] - topk_scores[qi, 1]) if k >= 2 else 0.0
        disagree = float(subspace_disagree[qi]) if subspace_disagree is not None else None
        truncated = bool(int(tok_lens[qi]) > max_tok_len) if tok_lens is not None else False
        cands = [
            {
                "gallery_idx": int(topk_indices[qi, j]),
                "gallery_id": str(gallery_ids[int(topk_indices[qi, j])]),
                "s1_score": float(topk_scores[qi, j]),
                "s2_score": None,
            }
            for j in range(k)
        ]
        records.append(
            {
                "query_idx": qi,
                "query_id": str(query_ids[qi]),
                "margin": margin,
                "subspace_disagree": disagree,
                "truncated": truncated,
                "routed": False,
                "candidates": cands,
            }
        )
    return records
