"""Phase 2 Pillar 1 models, losses, and training utilities."""

from src.models.losses import (
    WiSEOrthoLoss,
    action_counterfactual_loss,
    appearance_infonce_loss,
    kl_distillation_loss,
)
from src.models.siglip2_wrapper import (
    DEFAULT_ATTN_PROJS,
    DEFAULT_SIGLIP2_MODEL_ID,
    SigLIP2Wrapper,
    build_top_k_target_modules,
    get_backbone_dims,
    load_siglip2_backbone,
    resolve_torch_dtype,
    set_gradient_checkpointing,
    unwrap_backbone,
)
from src.models.train import (
    CCTVAugmentation,
    TrainConfig,
    WebDatasetCounterfactualDataset,
    build_cosine_scheduler,
    load_counterfactual_index,
    load_given_counterfactuals,
    run_training_steps,
)
from src.models.wise_ortho_dora import (
    AlphaGate,
    ResidualSubspaceHead,
    WiSEOrthoDoRA,
    compose_wise_embedding,
    compute_subspace_disagreement,
    gram_schmidt_orthogonalize,
)

__all__ = [
    "AlphaGate",
    "CCTVAugmentation",
    "DEFAULT_ATTN_PROJS",
    "DEFAULT_SIGLIP2_MODEL_ID",
    "ResidualSubspaceHead",
    "SigLIP2Wrapper",
    "TrainConfig",
    "WebDatasetCounterfactualDataset",
    "WiSEOrthoDoRA",
    "WiSEOrthoLoss",
    "action_counterfactual_loss",
    "appearance_infonce_loss",
    "build_cosine_scheduler",
    "build_top_k_target_modules",
    "compose_wise_embedding",
    "compute_subspace_disagreement",
    "get_backbone_dims",
    "gram_schmidt_orthogonalize",
    "kl_distillation_loss",
    "load_counterfactual_index",
    "load_given_counterfactuals",
    "load_siglip2_backbone",
    "resolve_torch_dtype",
    "run_training_steps",
    "set_gradient_checkpointing",
    "unwrap_backbone",
]
