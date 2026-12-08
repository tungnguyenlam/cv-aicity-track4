"""Metadata curation, zero-leakage train/val split, and Action×Scene core-set selection."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.paths import resolve_data_dir

DEFAULT_VAL_SHARD_IDS: set[int] = {70, 71, 72, 73, 74}
_SHARD_RE = re.compile(r"imgs_(\d+)")


def norm_str(s: str | None) -> str:
    """Normalize action/scene strings identically to scripts/exp1_metadata_audit.py."""
    if not s:
        return ""
    return re.sub(r"\s+", " ", s.strip().lower())


def parse_slot_key(image_path: str) -> tuple[str, int]:
    """Extract `(subdir, idx)` prompt slot key from a PAB image path.

    Examples:
        "train/imgs_0/goal/1234.jpg" -> ("goal", 1234)
        "imgs_0/wentwrong/56.webp" -> ("wentwrong", 56)
    """
    parts = [p for p in image_path.strip().split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Malformed image path for slot extraction: {image_path!r}")
    subdir = parts[-2]
    stem = parts[-1].rsplit(".", 1)[0]
    try:
        idx = int(stem)
    except ValueError as exc:
        raise ValueError(f"Non-integer image index in path: {image_path!r}") from exc
    return (subdir, idx)


def parse_shard_id(path_or_row: Path | dict[str, Any]) -> int:
    """Extract integer shard id from a shard JSON path or row metadata."""
    if isinstance(path_or_row, Path):
        match = _SHARD_RE.search(path_or_row.stem)
        if match:
            return int(match.group(1))
        raise ValueError(f"Cannot infer shard_id from path: {path_or_row}")

    if "shard_id" in path_or_row and path_or_row["shard_id"] is not None:
        return int(path_or_row["shard_id"])

    image_val = str(path_or_row.get("image", ""))
    match = _SHARD_RE.search(image_val)
    if match:
        return int(match.group(1))

    image_id = str(path_or_row.get("image_id", ""))
    if "_" in image_id:
        prefix = image_id.split("_", 1)[0]
        if prefix.isdigit():
            return int(prefix)

    raise ValueError(f"Cannot infer shard_id from row: {path_or_row!r}")


def discover_shard_jsons(data_dir: Path) -> list[Path]:
    """Find and numerically sort all `imgs_<id>.json` shard manifests in `data_dir`."""
    paths = [p for p in data_dir.glob("imgs_*.json") if _SHARD_RE.fullmatch(p.stem)]
    return sorted(paths, key=parse_shard_id)


def load_shard_rows(json_paths: list[Path]) -> list[dict[str, Any]]:
    """Load JSONL rows from shard files and attach normalized metadata fields."""
    rows: list[dict[str, Any]] = []
    for path in sorted(json_paths, key=parse_shard_id):
        shard_id = parse_shard_id(path)
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                is_anomaly = "normal" not in row or row.get("normal") is None
                raw_action = row.get("anomaly") if is_anomaly else row.get("normal")
                row["shard_id"] = shard_id
                row["slot_key"] = parse_slot_key(row["image"])
                row["is_anomaly"] = is_anomaly
                row["action_norm"] = norm_str(raw_action)
                row["scene_norm"] = norm_str(row.get("scene"))
                rows.append(row)
    return rows


def _dedupe_by_image(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate rows by `image` path while preserving input order."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    dups = 0
    for row in rows:
        img = row["image"]
        if img in seen:
            dups += 1
            continue
        seen.add(img)
        unique.append(row)
    return unique, dups


def split_train_val_disjoint(
    all_json_paths: list[Path],
    val_shard_ids: set[int] | None = None,
    val_slot_ratio: float | None = 0.40,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Hold out `val_shard_ids` and enforce zero `(subdir, idx)` slot overlap with train.

    Note on dataset structure: Every `imgs_<k>.json` shard samples ~74% of the same
    ~18.3k global prompt slots. Holding out ALL slots from multiple val shards
    eliminates >85-99% of train rows. When `val_slot_ratio` is in (0, 1), a
    stratified random subset of prompt slots present in `val_shard_ids` is
    assigned exclusively to `val_rows` (preserving shard isolation), and all
    overlapping prompt slots are stripped from `train_rows`. Set `val_slot_ratio=None`
    or `1.0` to retain all rows from `val_shard_ids`.
    """
    target_val_shards = set(DEFAULT_VAL_SHARD_IDS if val_shard_ids is None else val_shard_ids)
    all_rows = load_shard_rows(all_json_paths)

    raw_train: list[dict[str, Any]] = []
    raw_val: list[dict[str, Any]] = []
    for row in all_rows:
        if row["shard_id"] in target_val_shards:
            raw_val.append(row)
        else:
            raw_train.append(row)

    if val_slot_ratio is not None and not (0.0 < val_slot_ratio <= 1.0):
        raise ValueError(f"val_slot_ratio must be in (0, 1] or None, got {val_slot_ratio}")

    rng = random.Random(seed)
    val_slots_by_sub: dict[str, list[tuple[str, int]]] = defaultdict(list)
    seen_val_slots: set[tuple[str, int]] = set()
    for row in raw_val:
        slot = row["slot_key"]
        if slot not in seen_val_slots:
            seen_val_slots.add(slot)
            val_slots_by_sub[slot[0]].append(slot)

    if val_slot_ratio is None or val_slot_ratio >= 1.0:
        chosen_val_slots = seen_val_slots
    else:
        chosen_val_slots = set()
        for sub in sorted(val_slots_by_sub):
            sub_slots = sorted(val_slots_by_sub[sub])
            rng.shuffle(sub_slots)
            take = max(1, int(round(len(sub_slots) * val_slot_ratio)))
            chosen_val_slots.update(sub_slots[:take])

    val_rows = [r for r in raw_val if r["slot_key"] in chosen_val_slots]
    train_rows = [r for r in raw_train if r["slot_key"] not in chosen_val_slots]

    train_slots = {r["slot_key"] for r in train_rows}
    val_slots = {r["slot_key"] for r in val_rows}
    overlap = train_slots & val_slots
    assert len(overlap) == 0, f"Prompt-slot leakage detected: {len(overlap)} overlapping slots"

    train_shards_present = sorted({r["shard_id"] for r in train_rows})
    val_shards_present = sorted({r["shard_id"] for r in val_rows})

    leakage_audit_stats: dict[str, Any] = {
        "val_shard_ids_requested": sorted(target_val_shards),
        "val_shard_ids_present": val_shards_present,
        "train_shard_ids_present": train_shards_present,
        "val_slot_ratio": val_slot_ratio,
        "raw_total_rows": len(all_rows),
        "raw_train_rows": len(raw_train),
        "raw_val_rows": len(raw_val),
        "train_rows_kept": len(train_rows),
        "train_rows_stripped_for_slot_disjointness": len(raw_train) - len(train_rows),
        "val_rows_kept": len(val_rows),
        "val_rows_excluded_by_slot_partition": len(raw_val) - len(val_rows),
        "train_unique_slots": len(train_slots),
        "val_unique_slots": len(val_slots),
        "overlapping_slots_count": len(overlap),
        "train_normal_count": sum(1 for r in train_rows if not r["is_anomaly"]),
        "train_anomaly_count": sum(1 for r in train_rows if r["is_anomaly"]),
        "val_normal_count": sum(1 for r in val_rows if not r["is_anomaly"]),
        "val_anomaly_count": sum(1 for r in val_rows if r["is_anomaly"]),
    }
    return train_rows, val_rows, leakage_audit_stats


def _interleave_by_slot(
    rows: list[dict[str, Any]], rng: random.Random
) -> list[dict[str, Any]]:
    """Order rows within one stratum to maximize prompt-slot diversity early."""
    by_slot: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_slot[row["slot_key"]].append(row)

    buckets: list[list[dict[str, Any]]] = []
    for slot in sorted(by_slot):
        bucket = list(by_slot[slot])
        rng.shuffle(bucket)
        buckets.append(bucket)
    rng.shuffle(buckets)

    ordered: list[dict[str, Any]] = []
    max_len = max((len(b) for b in buckets), default=0)
    for round_idx in range(max_len):
        for bucket in buckets:
            if round_idx < len(bucket):
                ordered.append(bucket[round_idx])
    return ordered


def select_action_scene_coreset(
    train_rows: list[dict[str, Any]],
    budget: int = 200_000,
    falling_cap_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select an Action×Scene stratified core-set via greedy round-robin sampling.

    Prioritizes rare actions and rare `(action_norm, scene_norm)` strata first,
    caps `"falling"` at `int(budget * falling_cap_ratio)`, and prefers unseen
    prompt slots (`slot_key`) when drawing from each stratum.
    """
    if budget < 0:
        raise ValueError(f"budget must be non-negative, got {budget}")
    if not (0.0 <= falling_cap_ratio <= 1.0):
        raise ValueError(f"falling_cap_ratio must be in [0, 1], got {falling_cap_ratio}")

    rng = random.Random(seed)
    unique_rows, dup_count = _dedupe_by_image(train_rows)

    action_freq: Counter[str] = Counter(r["action_norm"] for r in unique_rows)
    strata_raw: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in unique_rows:
        strata_raw[(row["action_norm"], row["scene_norm"])].append(row)

    # Pre-order each stratum by interleaved prompt slots so round-robin stays slot-diverse.
    strata_rows: dict[tuple[str, str], list[dict[str, Any]]] = {
        key: _interleave_by_slot(items, rng) for key, items in strata_raw.items()
    }

    # Randomize tie-breaking among equal-frequency strata deterministically.
    tie_scores = {key: rng.random() for key in strata_rows}
    ordered_strata = sorted(
        strata_rows.keys(),
        key=lambda k: (action_freq[k[0]], len(strata_rows[k]), tie_scores[k]),
    )
    strata_pos: dict[tuple[str, str], int] = {k: 0 for k in ordered_strata}

    falling_cap = int(budget * falling_cap_ratio)
    falling_selected = 0
    selected: list[dict[str, Any]] = []
    used_slots: set[tuple[str, int]] = set()
    used_images: set[str] = set()

    def _pick_from_stratum(stratum_key: tuple[str, str]) -> dict[str, Any] | None:
        items = strata_rows[stratum_key]
        pos = strata_pos[stratum_key]
        if pos >= len(items):
            return None

        # Small bounded lookahead for a prompt slot not yet represented globally.
        lookahead_end = min(pos + 8, len(items))
        chosen_idx = pos
        for idx in range(pos, lookahead_end):
            if items[idx]["slot_key"] not in used_slots:
                chosen_idx = idx
                break

        if chosen_idx != pos:
            items[pos], items[chosen_idx] = items[chosen_idx], items[pos]
        strata_pos[stratum_key] = pos + 1
        return items[pos]

    # Phase 1: Guarantee coverage of unique actions (rarest first, respecting falling cap).
    seen_actions: set[str] = set()
    for stratum_key in ordered_strata:
        if len(selected) >= budget:
            break
        action = stratum_key[0]
        if action in seen_actions:
            continue
        if action == "falling" and falling_selected >= falling_cap:
            seen_actions.add(action)
            continue
        row = _pick_from_stratum(stratum_key)
        if row is None:
            continue
        seen_actions.add(action)
        selected.append(row)
        used_slots.add(row["slot_key"])
        used_images.add(row["image"])
        if action == "falling":
            falling_selected += 1

    # Phase 2: Greedy round-robin across all strata (rarest first) up to budget.
    active_strata = [k for k in ordered_strata if strata_pos[k] < len(strata_rows[k])]
    while len(selected) < budget and active_strata:
        next_active: list[tuple[str, str]] = []
        for stratum_key in active_strata:
            if len(selected) >= budget:
                break
            action = stratum_key[0]
            if action == "falling" and falling_selected >= falling_cap:
                continue
            row = _pick_from_stratum(stratum_key)
            if row is None:
                continue
            selected.append(row)
            used_slots.add(row["slot_key"])
            used_images.add(row["image"])
            if action == "falling":
                falling_selected += 1
            if strata_pos[stratum_key] < len(strata_rows[stratum_key]):
                next_active.append(stratum_key)
        active_strata = next_active

    input_actions = {r["action_norm"] for r in unique_rows}
    selected_actions = {r["action_norm"] for r in selected}
    input_scenes = {r["scene_norm"] for r in unique_rows}
    selected_scenes = {r["scene_norm"] for r in selected}
    input_strata = set(strata_rows.keys())
    selected_strata = {(r["action_norm"], r["scene_norm"]) for r in selected}
    input_slots = {r["slot_key"] for r in unique_rows}
    selected_slots = {r["slot_key"] for r in selected}

    n_sel = len(selected)
    n_norm = sum(1 for r in selected if not r["is_anomaly"])
    n_anom = n_sel - n_norm

    stats: dict[str, Any] = {
        "input_rows": len(train_rows),
        "unique_input_images": len(unique_rows),
        "duplicate_images_dropped": dup_count,
        "budget": budget,
        "selected_count": n_sel,
        "falling_cap": falling_cap,
        "falling_cap_ratio": falling_cap_ratio,
        "falling_count": falling_selected,
        "falling_share": round(falling_selected / max(n_sel, 1), 6),
        "unique_actions_input": len(input_actions),
        "unique_actions_selected": len(selected_actions),
        "action_retention": round(len(selected_actions) / max(len(input_actions), 1), 6),
        "unique_scenes_input": len(input_scenes),
        "unique_scenes_selected": len(selected_scenes),
        "scene_retention": round(len(selected_scenes) / max(len(input_scenes), 1), 6),
        "unique_strata_input": len(input_strata),
        "unique_strata_selected": len(selected_strata),
        "stratum_retention": round(len(selected_strata) / max(len(input_strata), 1), 6),
        "unique_slots_input": len(input_slots),
        "unique_slots_selected": len(selected_slots),
        "slot_retention": round(len(selected_slots) / max(len(input_slots), 1), 6),
        "normal_count": n_norm,
        "anomaly_count": n_anom,
        "normal_share": round(n_norm / max(n_sel, 1), 6),
        "anomaly_share": round(n_anom / max(n_sel, 1), 6),
    }
    return selected, stats


def build_distractor_matched_val(
    val_rows: list[dict[str, Any]],
    n_queries: int = 1000,
    distractor_ratio: float = 18.6,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build distractor-matched synthetic validation split (`val_syn_18x`).

    Samples a balanced 50/50 normal/anomaly query set and a unique image gallery
    of size `min(int(round(actual_n_queries * distractor_ratio)), len(unique_val))`,
    guaranteeing 100% of query GT images are included in the gallery.
    """
    if n_queries <= 0:
        raise ValueError(f"n_queries must be positive, got {n_queries}")
    if distractor_ratio < 1.0:
        raise ValueError(f"distractor_ratio must be >= 1.0, got {distractor_ratio}")

    rng = random.Random(seed)
    unique_rows, dup_count = _dedupe_by_image(val_rows)

    normal_pool = [r for r in unique_rows if not r["is_anomaly"]]
    anomaly_pool = [r for r in unique_rows if r["is_anomaly"]]
    rng.shuffle(normal_pool)
    rng.shuffle(anomaly_pool)

    # Prefer distinct prompt slots for queries first while maintaining exact 50/50 balance.
    def _prefer_unique_slots(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen_slots: set[tuple[str, int]] = set()
        primary: list[dict[str, Any]] = []
        secondary: list[dict[str, Any]] = []
        for row in pool:
            if row["slot_key"] not in seen_slots:
                seen_slots.add(row["slot_key"])
                primary.append(row)
            else:
                secondary.append(row)
        return primary + secondary

    normal_ordered = _prefer_unique_slots(normal_pool)
    anomaly_ordered = _prefer_unique_slots(anomaly_pool)

    per_class = min(n_queries // 2, len(normal_ordered), len(anomaly_ordered))
    norm_queries = normal_ordered[:per_class]
    anom_queries = anomaly_ordered[:per_class]

    query_rows = norm_queries + anom_queries
    rng.shuffle(query_rows)

    query_images = {r["image"] for r in query_rows}
    remaining = [r for r in unique_rows if r["image"] not in query_images]
    rng.shuffle(remaining)

    target_gallery_size = min(
        int(round(len(query_rows) * distractor_ratio)),
        len(unique_rows),
    )
    n_distractors = max(0, target_gallery_size - len(query_rows))
    gallery_rows = query_rows + remaining[:n_distractors]
    rng.shuffle(gallery_rows)

    image_to_gallery_idx = {r["image"]: idx for idx, r in enumerate(gallery_rows)}

    queries_out: list[dict[str, Any]] = []
    for q_idx, row in enumerate(query_rows):
        gt_idx = image_to_gallery_idx[row["image"]]
        queries_out.append(
            {
                "query_idx": q_idx,
                "query_id": row.get("image_id", row["image"]),
                "caption": row["caption"],
                "gt_image": row["image"],
                "gt_gallery_idx": gt_idx,
                "is_anomaly": row["is_anomaly"],
                "action_norm": row["action_norm"],
                "scene_norm": row["scene_norm"],
                "slot_key": list(row["slot_key"]),
                "shard_id": row["shard_id"],
            }
        )

    gt_present = sum(
        1
        for q in queries_out
        if gallery_rows[q["gt_gallery_idx"]]["image"] == q["gt_image"]
    )
    assert gt_present == len(queries_out), "GT presence verification failed"
    assert len({r["image"] for r in gallery_rows}) == len(gallery_rows)

    val_stats: dict[str, Any] = {
        "input_rows": len(val_rows),
        "unique_input_images": len(unique_rows),
        "duplicate_images_dropped": dup_count,
        "requested_n_queries": n_queries,
        "n_queries": len(queries_out),
        "n_normal_queries": len(norm_queries),
        "n_anomaly_queries": len(anom_queries),
        "normal_query_ratio": round(len(norm_queries) / max(len(queries_out), 1), 6),
        "anomaly_query_ratio": round(len(anom_queries) / max(len(queries_out), 1), 6),
        "gallery_size": len(gallery_rows),
        "n_distractors": n_distractors,
        "distractor_ratio_requested": distractor_ratio,
        "distractor_ratio_actual": round(
            len(gallery_rows) / max(len(queries_out), 1), 4
        ),
        "gt_presence_count": gt_present,
        "gt_presence_rate": round(gt_present / max(len(queries_out), 1), 6),
        "unique_query_slots": len({tuple(q["slot_key"]) for q in queries_out}),
        "unique_gallery_slots": len({r["slot_key"] for r in gallery_rows}),
    }

    manifest: dict[str, Any] = {
        "meta": val_stats,
        "queries": queries_out,
        "gallery": gallery_rows,
    }
    return manifest, val_stats


def _json_default(obj: Any) -> Any:
    if isinstance(obj, set):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build zero-leakage Action×Scene train core-set and val_syn_18x manifest."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing imgs_<id>.json shard files (defaults to resolve_data_dir()).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/curated"),
        help="Output directory for manifests and curation_report.json.",
    )
    parser.add_argument(
        "--val-shards",
        type=int,
        nargs="+",
        default=sorted(DEFAULT_VAL_SHARD_IDS),
        help="Shard IDs reserved exclusively for validation.",
    )
    parser.add_argument(
        "--val-slot-ratio",
        type=float,
        default=0.40,
        help="Fraction of val-shard prompt slots reserved exclusively for val (in (0, 1]).",
    )
    parser.add_argument("--budget", type=int, default=200_000, help="Train core-set budget.")
    parser.add_argument(
        "--falling-cap-ratio",
        type=float,
        default=0.10,
        help="Maximum fraction of core-set allocated to 'falling'.",
    )
    parser.add_argument("--n-queries", type=int, default=1000, help="Validation query count.")
    parser.add_argument(
        "--distractor-ratio",
        type=float,
        default=18.6,
        help="Gallery-to-query distractor ratio for val_syn_18x.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    data_dir = args.data_dir if args.data_dir is not None else resolve_data_dir()
    shard_paths = discover_shard_jsons(data_dir)
    if not shard_paths:
        raise FileNotFoundError(f"No imgs_*.json shard files found in {data_dir}")

    train_rows, val_rows, leakage_stats = split_train_val_disjoint(
        shard_paths,
        val_shard_ids=set(args.val_shards),
        val_slot_ratio=args.val_slot_ratio,
        seed=args.seed,
    )
    coreset_rows, coreset_stats = select_action_scene_coreset(
        train_rows,
        budget=args.budget,
        falling_cap_ratio=args.falling_cap_ratio,
        seed=args.seed,
    )
    val_manifest, val_stats = build_distractor_matched_val(
        val_rows,
        n_queries=args.n_queries,
        distractor_ratio=args.distractor_ratio,
        seed=args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    coreset_path = args.out_dir / "train_coreset_manifest.jsonl"
    with coreset_path.open("w", encoding="utf-8") as fh:
        for row in coreset_rows:
            fh.write(json.dumps(row, default=_json_default) + "\n")

    val_path = args.out_dir / "val_syn_18x_manifest.json"
    val_path.write_text(json.dumps(val_manifest, indent=2, default=_json_default), encoding="utf-8")

    report = {
        "data_dir": str(data_dir),
        "shards_discovered": len(shard_paths),
        "leakage_audit": leakage_stats,
        "coreset": coreset_stats,
        "val_syn_18x": val_stats,
    }
    report_path = args.out_dir / "curation_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
