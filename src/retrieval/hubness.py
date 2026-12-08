"""Hubness suppression: streaming QB-Norm (CSLS/DIS) and batch CSLS/DSL."""

from __future__ import annotations

import numpy as np


def _validate_2d(arr: np.ndarray, name: str) -> np.ndarray:
    """Convert array to non-empty 2D float32 and reject NaNs."""
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty 2D, got shape {out.shape}.")
    if np.isnan(out).any():
        raise ValueError(f"{name} contains NaN values.")
    return out


def apply_qb_norm_streaming(
    sims: np.ndarray,
    qb_sims: np.ndarray,
    k: int = 10,
    alpha: float = 0.5,
    mode: str = "csls",
    temp: float = 0.05,
) -> np.ndarray:
    """Apply streaming-safe Querybank Normalization using a disjoint reference querybank.

    Each query row in ``sims`` is normalized solely using column statistics from
    ``qb_sims``, making single-query outputs identical to batched outputs.
    """
    sims_arr = _validate_2d(sims, "sims")
    qb_arr = _validate_2d(qb_sims, "qb_sims")
    if sims_arr.shape[1] != qb_arr.shape[1]:
        raise ValueError(
            f"Gallery dimension mismatch: sims {sims_arr.shape[1]} != qb_sims {qb_arr.shape[1]}."
        )
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    if temp <= 0.0:
        raise ValueError(f"temp must be positive, got {temp}.")

    if mode == "csls":
        kk = min(k, qb_arr.shape[0])
        top_k_col = np.partition(qb_arr, -kk, axis=0)[-kk:]
        hub_penalty = top_k_col.mean(axis=0, keepdims=True)
        return (sims_arr - alpha * hub_penalty).astype(np.float32, copy=False)

    if mode == "dis":
        qb_f64 = qb_arr.astype(np.float64)
        max_qb = qb_f64.max(axis=0, keepdims=True)
        shifted = (qb_f64 - max_qb) / temp
        lse_qb = max_qb + temp * np.log(np.exp(shifted).sum(axis=0, keepdims=True) + 1e-12)
        return (sims_arr - alpha * lse_qb.astype(np.float32)).astype(np.float32, copy=False)

    raise ValueError(f"Unsupported QB-Norm mode {mode!r}; expected 'csls' or 'dis'.")


def apply_csls_batch(
    sims: np.ndarray,
    k: int = 10,
    alpha: float = 0.5,
) -> np.ndarray:
    """Apply batch-mode CSLS hubness penalty across query columns."""
    sims_arr = _validate_2d(sims, "sims")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")

    kk = min(k, sims_arr.shape[0])
    top_k_col = np.partition(sims_arr, -kk, axis=0)[-kk:]
    hub_penalty = top_k_col.mean(axis=0, keepdims=True)
    return (sims_arr - alpha * hub_penalty).astype(np.float32, copy=False)


def apply_dual_softmax(
    sims: np.ndarray,
    temp: float = 0.02,
) -> np.ndarray:
    """Apply batch-mode column-wise softmax re-weighting (Dual-Softmax / DSL)."""
    sims_arr = _validate_2d(sims, "sims")
    if temp <= 0.0:
        raise ValueError(f"temp must be positive, got {temp}.")

    scaled = sims_arr.astype(np.float64) / temp
    scaled = scaled - scaled.max(axis=0, keepdims=True)
    col_prior = np.exp(scaled)
    col_prior = col_prior / (col_prior.sum(axis=0, keepdims=True) + 1e-12)
    return (sims_arr * col_prior.astype(np.float32)).astype(np.float32, copy=False)
