"""Unit & integration tests for src/data/coreset.py and src/data/pack_tar.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from src.data import (
    build_distractor_matched_val,
    discover_shard_jsons,
    load_shard_rows,
    pack_manifest_to_tars,
    parse_slot_key,
    select_action_scene_coreset,
    split_train_val_disjoint,
)

AUDIT_DIR = Path("data/audit")
SHARD_PATHS = [AUDIT_DIR / f"imgs_{i}.json" for i in range(10)]


def test_parse_slot_key_variants() -> None:
    assert parse_slot_key("train/imgs_0/goal/1234.jpg") == ("goal", 1234)
    assert parse_slot_key("imgs_7/wentwrong/56.webp") == ("wentwrong", 56)
    assert parse_slot_key("full/0.png") == ("full", 0)
    with pytest.raises(ValueError):
        parse_slot_key("invalid.jpg")
    with pytest.raises(ValueError):
        parse_slot_key("train/imgs_0/goal/notanint.jpg")


@pytest.mark.skipif(
    not all(p.exists() for p in SHARD_PATHS),
    reason="Real 10 local shards in data/audit/ not present",
)
def test_real_10_shards_disjoint_coreset_and_val() -> None:
    discovered = discover_shard_jsons(AUDIT_DIR)
    assert [p.name for p in discovered] == [f"imgs_{i}.json" for i in range(10)]

    train_rows, val_rows, leakage_stats = split_train_val_disjoint(
        SHARD_PATHS,
        val_shard_ids={8, 9},
        seed=42,
    )

    assert set(leakage_stats["train_shard_ids_present"]) == set(range(8))
    assert set(leakage_stats["val_shard_ids_present"]) == {8, 9}
    assert leakage_stats["overlapping_slots_count"] == 0

    train_slots = {r["slot_key"] for r in train_rows}
    val_slots = {r["slot_key"] for r in val_rows}
    assert len(train_slots & val_slots) == 0
    assert all(r["shard_id"] in set(range(8)) for r in train_rows)
    assert all(r["shard_id"] in {8, 9} for r in val_rows)

    coreset_rows, coreset_stats = select_action_scene_coreset(
        train_rows,
        budget=20_000,
        falling_cap_ratio=0.10,
        seed=42,
    )
    assert len(coreset_rows) == 20_000
    assert coreset_stats["selected_count"] == 20_000
    assert coreset_stats["falling_share"] <= 0.10
    assert coreset_stats["falling_count"] <= 2_000
    assert coreset_stats["action_retention"] >= 0.95
    assert len({r["image"] for r in coreset_rows}) == 20_000
    assert len({r["slot_key"] for r in coreset_rows} & val_slots) == 0

    val_manifest, val_stats = build_distractor_matched_val(
        val_rows,
        n_queries=500,
        distractor_ratio=18.6,
        seed=42,
    )
    assert val_stats["n_queries"] == 500
    assert val_stats["n_normal_queries"] == 250
    assert val_stats["n_anomaly_queries"] == 250
    assert val_stats["gallery_size"] == 9_300
    assert len(val_manifest["gallery"]) == 9_300
    assert len({g["image"] for g in val_manifest["gallery"]}) == 9_300
    assert val_stats["gt_presence_rate"] == 1.0
    for q in val_manifest["queries"]:
        assert val_manifest["gallery"][q["gt_gallery_idx"]]["image"] == q["gt_image"]


@pytest.mark.skipif(
    not (AUDIT_DIR / "imgs_0.json").exists() or not (AUDIT_DIR / "imgs_0.zip").exists(),
    reason="data/audit/imgs_0.json and imgs_0.zip required",
)
def test_pack_manifest_to_tars_imgs0_subset(tmp_path: Path) -> None:
    rows = load_shard_rows([AUDIT_DIR / "imgs_0.json"])[:50]
    assert len(rows) == 50

    out_dir = tmp_path / "tars"
    summary = pack_manifest_to_tars(
        rows,
        zip_dir=AUDIT_DIR,
        out_dir=out_dir,
        prefix="subset",
        max_samples_per_tar=25,
    )

    assert summary["packed_count"] == 50
    assert summary["missing_count"] == 0
    assert summary["num_tars"] == 2
    assert summary["total_bytes"] > 0
    assert len(summary["tar_paths"]) == 2

    image_entries: list[str] = []
    json_entries: list[str] = []
    for tar_path in summary["tar_paths"]:
        with tarfile.open(tar_path, "r") as tf:
            members = tf.getmembers()
            assert len(members) == 50  # 25 images + 25 json metadata files
            for m in members:
                assert m.size > 0
                if m.name.endswith(".json"):
                    json_entries.append(m.name[:-5])
                    raw = tf.extractfile(m)
                    assert raw is not None
                    meta = json.loads(raw.read().decode("utf-8"))
                    assert "caption" in meta and "image" in meta
                else:
                    image_entries.append(m.name.rsplit(".", 1)[0])

    assert len(image_entries) == 50
    assert len(json_entries) == 50
    assert set(image_entries) == set(json_entries)


@pytest.mark.skipif(
    not all(p.exists() for p in SHARD_PATHS),
    reason="Real 10 local shards in data/audit/ not present",
)
def test_coreset_cli_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "curated"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data.coreset",
            "--data-dir",
            str(AUDIT_DIR),
            "--out-dir",
            str(out_dir),
            "--val-shards",
            "8",
            "9",
            "--budget",
            "2000",
            "--n-queries",
            "200",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (out_dir / "train_coreset_manifest.jsonl").exists()
    assert (out_dir / "val_syn_18x_manifest.json").exists()
    assert (out_dir / "curation_report.json").exists()
    report = json.loads((out_dir / "curation_report.json").read_text(encoding="utf-8"))
    assert report["leakage_audit"]["overlapping_slots_count"] == 0
    assert report["coreset"]["selected_count"] == 2000
    assert report["val_syn_18x"]["n_queries"] == 200
    assert report["val_syn_18x"]["gallery_size"] == 3720
    assert "curation" in proc.stdout or "leakage_audit" in proc.stdout
