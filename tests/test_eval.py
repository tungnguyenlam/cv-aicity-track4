"""Unit tests for src/eval/metrics.py and src/eval/submission.py."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from src.eval import (
    compute_retrieval_metrics,
    export_submission,
    load_gallery_ids_from_zip,
    validate_submission,
)


def test_compute_retrieval_metrics_single_positive() -> None:
    sims = np.array(
        [
            [0.9, 0.4, 0.2, 0.1],  # GT=0 -> rank 1, margin=0.5
            [0.8, 0.6, 0.3, 0.1],  # GT=1 -> rank 2, margin=0.2
            [0.7, 0.5, 0.4, 0.2],  # GT=3 -> rank 4, margin=0.2
        ],
        dtype=np.float32,
    )
    res = compute_retrieval_metrics(sims, gt_indices=[0, 1, 3])
    assert res["R@1"] == pytest.approx(100.0 / 3, abs=1e-3)
    assert res["R@5"] == 100.0
    assert res["R@10"] == 100.0
    assert res["R@12"] == 100.0
    expected_map = 100.0 * (1.0 + 0.5 + 0.25) / 3.0
    assert res["mAP"] == pytest.approx(expected_map, abs=1e-3)
    # All 3 queries have Top-1 = col 0 -> unique_top1 = 1, collision_pct = 100%
    assert res["unique_top1"] == 1
    assert res["collision_pct"] == 100.0
    assert res["margin_quantiles"]["p50"] == pytest.approx(0.2, abs=1e-5)


def test_compute_retrieval_metrics_multi_positive_and_assigned() -> None:
    sims = np.array(
        [
            [0.9, 0.8, 0.3, 0.1],  # order: 0, 1, 2, 3; GT={0, 2} -> ranks 1, 3 -> AP = (1/1 + 2/3)/2 = 5/6
            [0.85, 0.7, 0.6, 0.2],  # order: 0, 1, 2, 3; GT={1} -> rank 2 -> AP = 0.5
        ],
        dtype=np.float32,
    )
    res = compute_retrieval_metrics(sims, gt_indices=[{0, 2}, {1}])
    assert res["R@1"] == 50.0
    assert res["mAP"] == pytest.approx(100.0 * ((5.0 / 6.0) + 0.5) / 2.0, abs=1e-3)

    # With injective assigned_top1=[0, 1]: query 1 moves col 1 to rank 1 -> R@1=100, collision=0%
    res_assigned = compute_retrieval_metrics(sims, gt_indices=[{0, 2}, {1}], assigned_top1=[0, 1])
    assert res_assigned["R@1"] == 100.0
    assert res_assigned["unique_top1"] == 2
    assert res_assigned["collision_pct"] == 0.0
    assert res_assigned["mAP"] == pytest.approx(100.0 * ((5.0 / 6.0) + 1.0) / 2.0, abs=1e-3)


def test_compute_retrieval_metrics_unlabeled() -> None:
    sims = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
    res = compute_retrieval_metrics(sims)
    assert res["mAP"] is None
    assert res["unique_top1"] == 2
    assert res["collision_pct"] == 0.0
    assert res["margin_quantiles"]["p50"] == pytest.approx(0.7, abs=1e-5)


def test_export_and_validate_submission(tmp_path: Path) -> None:
    q_idx = tmp_path / "query_index.txt"
    q_idx.write_text("Q_A\nQ_B\n", encoding="utf-8")

    gal_zip = tmp_path / "gallery.zip"
    gallery_ids = [f"G{i:03d}" for i in range(15)]
    with ZipFile(gal_zip, "w") as zf:
        zf.writestr("gallery/", b"")
        for gid in gallery_ids:
            zf.writestr(f"gallery/{gid}.jpg", b"fake")

    loaded_ids = load_gallery_ids_from_zip(gal_zip)
    assert loaded_ids == set(gallery_ids)

    candidates = [
        {"query_index": "Q_B", "top12_paths_64": [f"gallery/{g}.jpg" for g in gallery_ids[2:14]]},
        {"query_index": "Q_A", "top12_paths_64": [f"gallery/{g}.jpg" for g in gallery_ids[:12]]},
    ]
    out_dir = tmp_path / "sub"
    txt_path, zip_path = export_submission(
        candidates, q_idx, out_dir, valid_gallery_ids=loaded_ids
    )
    lines = txt_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    # Must be ordered by query_index.txt (Q_A first, Q_B second), bare stems only
    assert lines[0] == " ".join(gallery_ids[:10])
    assert lines[1] == " ".join(gallery_ids[2:12])

    report_txt = validate_submission(txt_path, q_idx, valid_gallery_ids=loaded_ids)
    report_zip = validate_submission(zip_path, q_idx, valid_gallery_ids=loaded_ids)
    assert report_txt["valid"] is True
    assert report_zip["valid"] is True


def test_validate_submission_rejects_bad_inputs(tmp_path: Path) -> None:
    q_idx = tmp_path / "query_index.txt"
    q_idx.write_text("Q1\nQ2\n", encoding="utf-8")
    valid = {f"G{i}" for i in range(12)}

    # Duplicate within line
    bad_dup = tmp_path / "dup.txt"
    bad_dup.write_text(
        "G0 G0 G2 G3 G4 G5 G6 G7 G8 G9\nG1 G2 G3 G4 G5 G6 G7 G8 G9 G10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_submission(bad_dup, q_idx, valid_gallery_ids=valid)

    # NaN token
    bad_nan = tmp_path / "nan.txt"
    bad_nan.write_text(
        "G0 nan G2 G3 G4 G5 G6 G7 G8 G9\nG1 G2 G3 G4 G5 G6 G7 G8 G9 G10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="NaN"):
        validate_submission(bad_nan, q_idx, valid_gallery_ids=valid)

    # Unknown gallery ID
    bad_unk = tmp_path / "unk.txt"
    bad_unk.write_text(
        "G0 UNKNOWN G2 G3 G4 G5 G6 G7 G8 G9\nG1 G2 G3 G4 G5 G6 G7 G8 G9 G10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown"):
        validate_submission(bad_unk, q_idx, valid_gallery_ids=valid)

    # Wrong line count
    bad_cnt = tmp_path / "cnt.txt"
    bad_cnt.write_text("G0 G1 G2 G3 G4 G5 G6 G7 G8 G9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Line count mismatch"):
        validate_submission(bad_cnt, q_idx, valid_gallery_ids=valid)
