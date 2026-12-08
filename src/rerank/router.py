"""Multi-signal hard-query router for selective VLM reranking."""

from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

DEFAULT_STREAMING_MARGIN_THRESHOLD = 0.05
TRIGGER_NAMES = (
    "low_margin",
    "subspace_disagree",
    "top1_collision",
    "truncated_low_margin",
)


def compute_subspace_disagreement(
    sims_app: np.ndarray,
    sims_act: np.ndarray,
    top_k: int = 5,
) -> np.ndarray:
    """Compute per-query Top-K Jaccard disagreement between two similarity matrices.

    Returns ``1 - |TopK_app ∩ TopK_act| / |TopK_app ∪ TopK_act|`` in ``[0, 1]`` for
    each query row, breaking ties deterministically by smaller gallery index.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    app_arr = np.asarray(sims_app, dtype=np.float64)
    act_arr = np.asarray(sims_act, dtype=np.float64)
    if app_arr.ndim != 2 or act_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D similarity matrices, got shapes {app_arr.shape} and {act_arr.shape}."
        )
    if app_arr.shape != act_arr.shape:
        raise ValueError(
            f"Similarity matrix shape mismatch: {app_arr.shape} != {act_arr.shape}."
        )
    n_q, n_g = app_arr.shape
    if n_q == 0 or n_g == 0:
        raise ValueError(f"Similarity matrices must be non-empty, got shape {app_arr.shape}.")
    if np.isnan(app_arr).any() or np.isnan(act_arr).any():
        raise ValueError("Similarity matrices must not contain NaN values.")

    k = min(top_k, n_g)
    disagree = np.empty(n_q, dtype=np.float64)
    for qi in range(n_q):
        top_app = set(np.argsort(-app_arr[qi], kind="stable")[:k].tolist())
        top_act = set(np.argsort(-act_arr[qi], kind="stable")[:k].tolist())
        union_size = len(top_app | top_act)
        inter_size = len(top_app & top_act)
        disagree[qi] = 1.0 - (inter_size / union_size)
    return disagree


def _extract_margin(rec: Mapping[str, Any]) -> float:
    """Extract Stage-1 Top-1 vs Top-2 margin from a candidate record."""
    if rec.get("margin") is not None:
        margin = float(rec["margin"])
        if not math.isfinite(margin):
            raise ValueError(f"Non-finite margin in record {rec.get('query_id')!r}: {margin}")
        return margin

    cands = rec.get("candidates")
    if isinstance(cands, Sequence) and len(cands) >= 2:
        return float(cands[0]["s1_score"]) - float(cands[1]["s1_score"])
    if isinstance(cands, Sequence) and len(cands) == 1:
        return 0.0
    raise ValueError(f"Record {rec.get('query_id')!r} missing both 'margin' and candidates.")


def _extract_top1_id(rec: Mapping[str, Any]) -> str | int | None:
    """Extract the Stage-1 Top-1 gallery identifier for collision detection."""
    cands = rec.get("candidates")
    if not cands:
        return None
    top1 = cands[0]
    if top1.get("gallery_id") is not None:
        return str(top1["gallery_id"])
    if top1.get("gallery_idx") is not None:
        return int(top1["gallery_idx"])
    return None


def _compute_hardness_key(
    idx: int,
    rec: Mapping[str, Any],
    reasons: Sequence[str],
    margins: np.ndarray,
    min_margin: float,
    margin_span: float,
) -> tuple[float, float, float, int, int]:
    """Deterministic hardness sort key (negated so ascending sort puts hardest first)."""
    reason_set = set(reasons)
    margin = float(margins[idx])
    margin_hardness = (
        (float(np.max(margins)) - margin) / (margin_span + 1e-9)
        if margin_span > 0.0
        else 0.0
    )
    raw_disagree = rec.get("subspace_disagree")
    disagree_val = (
        float(raw_disagree)
        if raw_disagree is not None and math.isfinite(float(raw_disagree))
        else 0.0
    )
    hardness = (
        (1.0 if "top1_collision" in reason_set else 0.0)
        + (0.75 if "truncated_low_margin" in reason_set else 0.0)
        + disagree_val
        + margin_hardness
    )
    query_idx = int(rec.get("query_idx", idx))
    return (-hardness, margin, -disagree_val, query_idx, idx)


def route_candidates(
    records: Sequence[Mapping[str, Any]],
    tau_margin: float = 0.35,
    margin_threshold: float | None = None,
    disagree_threshold: float | None = 0.4,
    use_collision_trigger: bool = True,
    use_truncation_trigger: bool = True,
    streaming: bool = False,
    budget_cap: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Annotate Stage-1 candidate records with hard-query routing decisions.

    Triggers:
      1. ``low_margin``: Stage-1 margin ``<= Q_tau(margins)`` in batch mode, or
         ``<= margin_threshold`` in ``streaming=True`` mode.
      2. ``subspace_disagree``: ``subspace_disagree >= disagree_threshold`` when present.
      3. ``top1_collision`` (only when ``use_collision_trigger=True`` and
         ``streaming=False``) OR ``truncated_low_margin`` (``truncated=True`` with
         ``margin <= median`` in batch mode or ``<= 2 * margin_threshold`` in streaming).
    """
    if not (0.0 <= tau_margin <= 1.0):
        raise ValueError(f"tau_margin must be in [0, 1], got {tau_margin}.")
    if budget_cap is not None and not (0.0 <= budget_cap <= 1.0):
        raise ValueError(f"budget_cap must be in [0, 1], got {budget_cap}.")

    trigger_counts = {name: 0 for name in TRIGGER_NAMES}
    if not records:
        return [], {
            "total_queries": 0,
            "routed_count": 0,
            "routed_pct": 0.0,
            "trigger_counts": trigger_counts,
            "margin_cutoff": None,
            "median_margin": None,
            "streaming": streaming,
            "budget_cap": budget_cap,
            "pre_cap_routed_count": 0,
        }

    copied = [copy.deepcopy(dict(rec)) for rec in records]
    n_q = len(copied)
    margins = np.array([_extract_margin(rec) for rec in copied], dtype=np.float64)

    if streaming:
        median_margin: float | None = None
        effective_thr = (
            float(margin_threshold)
            if margin_threshold is not None
            else DEFAULT_STREAMING_MARGIN_THRESHOLD
        )
        margin_cutoff: float | None = effective_thr
        truncation_margin_cutoff = 2.0 * effective_thr
    else:
        median_margin = float(np.median(margins))
        if margin_threshold is not None:
            margin_cutoff = float(margin_threshold)
        elif tau_margin <= 0.0:
            margin_cutoff = None
        elif tau_margin >= 1.0:
            margin_cutoff = float(np.max(margins))
        else:
            margin_cutoff = float(np.quantile(margins, tau_margin))
        truncation_margin_cutoff = median_margin

    top1_ids: list[str | int | None] = []
    top1_counts: Counter[str | int] = Counter()
    if use_collision_trigger and not streaming:
        top1_ids = [_extract_top1_id(rec) for rec in copied]
        top1_counts = Counter(tid for tid in top1_ids if tid is not None)

    all_reasons: list[list[str]] = []
    for qi, rec in enumerate(copied):
        reasons: list[str] = []
        margin = float(margins[qi])

        if margin_cutoff is not None and margin <= margin_cutoff:
            reasons.append("low_margin")

        raw_disagree = rec.get("subspace_disagree")
        if disagree_threshold is not None and raw_disagree is not None:
            disagree_val = float(raw_disagree)
            if math.isfinite(disagree_val) and disagree_val >= disagree_threshold:
                reasons.append("subspace_disagree")

        if use_collision_trigger and not streaming:
            tid = top1_ids[qi]
            if tid is not None and top1_counts[tid] > 1:
                reasons.append("top1_collision")

        if use_truncation_trigger and bool(rec.get("truncated", False)):
            if margin <= truncation_margin_cutoff:
                reasons.append("truncated_low_margin")

        all_reasons.append(reasons)

    triggered_indices = [i for i, reasons in enumerate(all_reasons) if reasons]
    pre_cap_routed_count = len(triggered_indices)

    if budget_cap is not None:
        max_routed = int(math.floor(budget_cap * n_q + 1e-9))
        if pre_cap_routed_count > max_routed:
            min_m = float(np.min(margins))
            span_m = float(np.max(margins)) - min_m
            ranked = sorted(
                triggered_indices,
                key=lambda idx: _compute_hardness_key(
                    idx, copied[idx], all_reasons[idx], margins, min_m, span_m
                ),
            )
            kept = set(ranked[:max_routed])
            for idx in triggered_indices:
                if idx not in kept:
                    all_reasons[idx] = []

    routed_count = 0
    for rec, reasons in zip(copied, all_reasons):
        is_routed = bool(reasons)
        rec["routed"] = is_routed
        rec["route_reasons"] = reasons
        if is_routed:
            routed_count += 1
            for reason in reasons:
                trigger_counts[reason] += 1

    stats = {
        "total_queries": n_q,
        "routed_count": routed_count,
        "routed_pct": round(100.0 * routed_count / n_q, 4),
        "trigger_counts": trigger_counts,
        "margin_cutoff": margin_cutoff,
        "median_margin": median_margin,
        "streaming": streaming,
        "budget_cap": budget_cap,
        "pre_cap_routed_count": pre_cap_routed_count,
    }
    return copied, stats


def sweep_routing_budgets(
    records: Sequence[Mapping[str, Any]],
    budgets: Sequence[float] = (0.20, 0.30, 0.35, 0.50, 1.00),
    *,
    disagree_threshold: float | None = 0.4,
    use_collision_trigger: bool = True,
    use_truncation_trigger: bool = True,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Generate monotonically ordered budget-sweep masks for Pareto evaluation."""
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be positive when provided, got {top_k}.")

    sweep_results: list[dict[str, Any]] = []
    for raw_budget in sorted(float(b) for b in budgets):
        if not (0.0 <= raw_budget <= 1.0):
            raise ValueError(f"Each budget must be in [0, 1], got {raw_budget}.")

        routed_records, stats = route_candidates(
            records,
            tau_margin=raw_budget,
            disagree_threshold=disagree_threshold,
            use_collision_trigger=use_collision_trigger,
            use_truncation_trigger=use_truncation_trigger,
            streaming=False,
            budget_cap=raw_budget,
        )
        routed_mask = [bool(rec["routed"]) for rec in routed_records]
        routed_indices = [i for i, flag in enumerate(routed_mask) if flag]
        est_passes = 0
        for idx in routed_indices:
            n_cands = len(routed_records[idx].get("candidates", []))
            est_passes += min(n_cands, top_k) if top_k is not None else n_cands

        sweep_results.append(
            {
                "budget": raw_budget,
                "routed_count": stats["routed_count"],
                "routed_pct": stats["routed_pct"],
                "routed_mask": routed_mask,
                "routed_indices": routed_indices,
                "estimated_rerank_passes": est_passes,
                "trigger_counts": stats["trigger_counts"],
                "margin_cutoff": stats["margin_cutoff"],
                "routed_records": routed_records,
            }
        )
    return sweep_results
