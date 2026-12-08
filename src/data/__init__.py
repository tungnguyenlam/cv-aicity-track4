"""Dataset curation, slot-disjoint splitting, and WebDataset tar packing."""

from src.data.coreset import (
    DEFAULT_VAL_SHARD_IDS,
    build_distractor_matched_val,
    discover_shard_jsons,
    load_shard_rows,
    norm_str,
    parse_shard_id,
    parse_slot_key,
    select_action_scene_coreset,
    split_train_val_disjoint,
)
from src.data.pack_tar import pack_manifest_to_tars

__all__ = [
    "DEFAULT_VAL_SHARD_IDS",
    "build_distractor_matched_val",
    "discover_shard_jsons",
    "load_shard_rows",
    "norm_str",
    "pack_manifest_to_tars",
    "parse_shard_id",
    "parse_slot_key",
    "select_action_scene_coreset",
    "split_train_val_disjoint",
]
