"""CPU tests for offline Stage-2 fusion / metrics (src/rerank/sweep.py) and Stage-1 candidate dumps."""

from __future__ import annotations

import numpy as np
import pytest

from src.rerank.sweep import apply_config, fuse_record, gt_rank_after, rank_metrics


def _rec(qid: str, gids: list[str], s1: list[float], gt: str, gt_rank: int) -> dict:
    return {
        "query_id": qid,
        "margin": s1[0] - s1[1],
        "candidates": [{"gallery_id": g, "s1_score": s} for g, s in zip(gids, s1)],
        "gt_gallery_id": gt,
        "gt_rank": gt_rank,
    }


def test_pure_reranker_reorders_only_top_k() -> None:
    rec = _rec("q", ["a", "b", "c", "d"], [0.9, 0.8, 0.7, 0.6], gt="c", gt_rank=3)
    s2 = {("q", "a"): {"logit": -1.0}, ("q", "b"): {"logit": 0.0}, ("q", "c"): {"logit": 3.0}}
    order = fuse_record(rec, s2, k=3, w=1.0)
    assert order == ["c", "b", "a", "d"]
    assert gt_rank_after(rec, order) == 1


def test_blend_zero_keeps_stage1_and_missing_pair_returns_none() -> None:
    rec = _rec("q", ["a", "b", "c"], [0.9, 0.8, 0.7], gt="b", gt_rank=2)
    s2 = {("q", "a"): {"logit": -5.0}, ("q", "b"): {"logit": 5.0}, ("q", "c"): {"logit": 0.0}}
    assert fuse_record(rec, s2, k=3, w=0.0) == ["a", "b", "c"]
    del s2[("q", "c")]
    assert fuse_record(rec, s2, k=3, w=1.0) is None


def test_gt_outside_list_keeps_stage1_rank_and_metrics() -> None:
    rec = _rec("q", ["a", "b"], [0.9, 0.8], gt="z", gt_rank=73)
    assert gt_rank_after(rec, ["b", "a"]) == 73
    m = rank_metrics([1, 2, 4, 73])
    assert m["mAP"] == pytest.approx(100 * np.mean([1, 0.5, 0.25, 1 / 73]), abs=0.01)
    assert m["R@1"] == 25.0 and m["R@5"] == 75.0 and m["R@10"] == 75.0


def test_apply_config_counts_flips_and_unscored() -> None:
    r1 = _rec("q1", ["a", "b"], [0.9, 0.8], gt="b", gt_rank=2)
    r2 = _rec("q2", ["c", "d"], [0.9, 0.1], gt="c", gt_rank=1)
    s2 = {("q1", "a"): {"logit": 0.0}, ("q1", "b"): {"logit": 2.0}}
    rankings, st = apply_config([r1, r2], s2, [True, True], k=2, w=1.0)
    assert rankings == [["b", "a"], ["c", "d"]]
    assert st == {"routed": 2, "top1_flips": 1, "unscored_routed": 1}


def test_stage1_candidates_gt_rank_and_disagreement() -> None:
    from scripts.eval_stage1 import stage1_candidates

    class Tok:
        def encode(self, s: str, add_special_tokens: bool = True) -> list[int]:
            return s.split()

    sims = np.array([[0.1, 0.9, 0.5, 0.3], [0.8, 0.2, 0.1, 0.0]])
    recs = stage1_candidates(sims, ["0", "1"], ["g0", "g1", "g2", "g3"], ["x y", "z"], Tok(), k=2, gt=[2, 3],
                             sims_app=sims, sims_act=sims[:, ::-1].copy(), raw_caps=["X Y", "Z"])
    assert [c["gallery_id"] for c in recs[0]["candidates"]] == ["g1", "g2"]
    assert recs[0]["gt_rank"] == 2 and recs[1]["gt_rank"] == 4
    assert recs[0]["margin"] == pytest.approx(0.4)
    assert recs[0]["caption_raw"] == "X Y"
    assert 0.0 <= recs[0]["subspace_disagree"] <= 1.0
