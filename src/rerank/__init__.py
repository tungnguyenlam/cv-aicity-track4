"""Phase 3 Pillar 2: Multi-signal routing and Qwen3-VL-Reranker-2B scoring."""

from src.rerank.qwen_reranker import (
    DirImageResolver,
    QwenVLReranker,
    RerankScoreCache,
    ZipImageResolver,
    apply_rerank_fusion,
    load_captions_by_id,
    rerank_routed_candidates,
    resize_for_qwen3,
)
from src.rerank.router import (
    compute_subspace_disagreement,
    route_candidates,
    sweep_routing_budgets,
)

__all__ = [
    "DirImageResolver",
    "QwenVLReranker",
    "RerankScoreCache",
    "ZipImageResolver",
    "apply_rerank_fusion",
    "compute_subspace_disagreement",
    "load_captions_by_id",
    "rerank_routed_candidates",
    "resize_for_qwen3",
    "route_candidates",
    "sweep_routing_budgets",
]
