#!/usr/bin/env python3
"""Exp 1: PAB Track 4 Metadata, Redundancy, Counterfactual Alignment & Core-Set Audit."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

AUDIT_DIR = Path("data/audit")
OUT_DIR = Path("runs/exp1_metadata_audit")


def norm_str(s: str | None) -> str:
    if not s:
        return ""
    return re.sub(r"\s+", " ", s.strip().lower())


def approx_tokens(text: str) -> int:
    # Conservative whitespace + punctuation wordpiece proxy (~1.3x words)
    return int(round(len(text.split()) * 1.25))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shard_paths = sorted(
        AUDIT_DIR.glob("imgs_*.json"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    assert shard_paths, f"No imgs_*.json found in {AUDIT_DIR}"

    total_rows = 0
    per_shard_counts: dict[str, int] = {}
    subdir_counts = Counter()
    unique_slots: set[tuple[str, int]] = set()
    slot_shards: dict[tuple[str, int], int] = Counter()

    normal_actions = Counter()
    anomaly_actions = Counter()
    scenes = Counter()
    strata = Counter()

    # Saturation curves as we add shards 0..K
    cum_slots: set[tuple[str, int]] = set()
    cum_actions: set[str] = set()
    cum_scenes: set[str] = set()
    cum_strata: set[tuple[str, str]] = set()
    saturation_curve = []

    goal_full_paired_total = 0
    goal_full_same_scene = 0
    goal_full_diff_action = 0
    dup_image_ids = 0
    train_word_lens: list[int] = []
    train_tok_est: list[int] = []

    for sp in shard_paths:
        rows = [json.loads(line) for line in sp.open() if line.strip()]
        per_shard_counts[sp.name] = len(rows)
        total_rows += len(rows)

        seen_ids = set()
        by_sub: dict[str, dict[int, dict]] = defaultdict(dict)

        for r in rows:
            iid = r.get("image_id", "")
            if iid in seen_ids:
                dup_image_ids += 1
            seen_ids.add(iid)

            parts = r["image"].split("/")
            sub, fname = parts[2], parts[3]
            idx = int(fname.split(".")[0])
            by_sub[sub][idx] = r

            subdir_counts[sub] += 1
            slot = (sub, idx)
            unique_slots.add(slot)
            slot_shards[slot] += 1
            cum_slots.add(slot)

            sc = norm_str(r.get("scene"))
            scenes[sc] += 1
            cum_scenes.add(sc)

            if "normal" in r:
                act = norm_str(r["normal"])
                normal_actions[act] += 1
            else:
                act = norm_str(r.get("anomaly"))
                anomaly_actions[act] += 1

            cum_actions.add(act)
            strata[(act, sc)] += 1
            cum_strata.add((act, sc))

            cap = r.get("caption", "")
            train_word_lens.append(len(cap.split()))
            train_tok_est.append(approx_tokens(cap))

        # Check intra-shard goal vs full alignment on identical numeric index
        shared_gf = set(by_sub["goal"].keys()) & set(by_sub["full"].keys())
        goal_full_paired_total += len(shared_gf)
        for idx in shared_gf:
            g = by_sub["goal"][idx]
            f = by_sub["full"][idx]
            if norm_str(g.get("scene")) == norm_str(f.get("scene")):
                goal_full_same_scene += 1
            if norm_str(g.get("normal")) != norm_str(f.get("anomaly")):
                goal_full_diff_action += 1

        saturation_curve.append(
            {
                "num_shards": len(saturation_curve) + 1,
                "cum_rows": total_rows,
                "unique_prompt_slots": len(cum_slots),
                "unique_actions": len(cum_actions),
                "unique_scenes": len(cum_scenes),
                "unique_action_scene_strata": len(cum_strata),
            }
        )

    # Real test queries audit
    qt_path = AUDIT_DIR / "query_text.json"
    test_queries = [json.loads(l) for l in qt_path.open() if l.strip()]
    test_word_lens = [len(q["caption"].split()) for q in test_queries]
    test_tok_est = [approx_tokens(q["caption"]) for q in test_queries]
    test_change_dist = Counter(q.get("change", "NONE") for q in test_queries)

    avg_per_shard = total_rows / len(shard_paths)
    projected_75_shards = int(round(avg_per_shard * 75))

    def pct_over(vals: list[int], thr: int) -> float:
        return round(100.0 * sum(v > thr for v in vals) / max(len(vals), 1), 2)

    all_actions = normal_actions + anomaly_actions
    long_tail_le5 = sum(1 for c in all_actions.values() if c <= 5)
    long_tail_eq1 = sum(1 for c in all_actions.values() if c == 1)

    report = {
        "shards_audited": len(shard_paths),
        "total_rows_audited": total_rows,
        "avg_rows_per_shard": round(avg_per_shard, 1),
        "projected_total_75_shards": projected_75_shards,
        "subdir_counts": dict(subdir_counts),
        "normal_vs_anomaly_pct": {
            "normal_pct": round(100.0 * subdir_counts["goal"] / total_rows, 2),
            "anomaly_pct": round(
                100.0 * (subdir_counts["full"] + subdir_counts["wentwrong"]) / total_rows, 2
            ),
        },
        "redundancy": {
            "unique_prompt_slots_in_audited_shards": len(unique_slots),
            "mean_generations_per_slot_in_10_shards": round(
                total_rows / max(len(unique_slots), 1), 2
            ),
            "projected_generations_per_slot_in_75_shards": round(
                projected_75_shards / max(len(unique_slots), 1), 1
            ),
            "duplicate_image_ids_in_audited": dup_image_ids,
        },
        "counterfactual_structure": {
            "explicit_hard_i_hard_c_fields_present": False,
            "intra_shard_goal_full_shared_index_pairs": goal_full_paired_total,
            "avg_goal_full_pairs_per_shard": round(
                goal_full_paired_total / len(shard_paths), 1
            ),
            "goal_full_same_scene_pct": round(
                100.0 * goal_full_same_scene / max(goal_full_paired_total, 1), 2
            ),
            "goal_full_diff_action_pct": round(
                100.0 * goal_full_diff_action / max(goal_full_paired_total, 1), 2
            ),
        },
        "action_scene_diversity": {
            "unique_normal_actions": len(normal_actions),
            "unique_anomaly_actions": len(anomaly_actions),
            "unique_total_actions": len(all_actions),
            "unique_scenes": len(scenes),
            "unique_action_scene_strata": len(strata),
            "actions_with_le_5_occurrences_in_10_shards": long_tail_le5,
            "actions_with_1_occurrence_in_10_shards": long_tail_eq1,
            "top_10_normal_actions": normal_actions.most_common(10),
            "top_10_anomaly_actions": anomaly_actions.most_common(10),
        },
        "saturation_curve": saturation_curve,
        "caption_lengths": {
            "train_words_mean": round(mean(train_word_lens), 1),
            "train_words_median": median(train_word_lens),
            "train_words_max": max(train_word_lens),
            "train_est_tokens_gt_64_pct": pct_over(train_tok_est, 64),
            "train_est_tokens_gt_77_pct": pct_over(train_tok_est, 77),
            "test_queries_count": len(test_queries),
            "test_words_mean": round(mean(test_word_lens), 1),
            "test_words_median": median(test_word_lens),
            "test_words_max": max(test_word_lens),
            "test_est_tokens_gt_64_pct": pct_over(test_tok_est, 64),
            "test_est_tokens_gt_77_pct": pct_over(test_tok_est, 77),
            "test_change_field_dist": dict(test_change_dist),
        },
    }

    out_json = OUT_DIR / "report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
