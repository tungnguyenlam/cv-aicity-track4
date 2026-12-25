"""Tests for candidate-level CH-SIA and the M4 (M3 + CH-SIA) ranking assembly."""

from __future__ import annotations

import numpy as np

from src.assignment import solve_chsia, solve_chsia_candidates
from src.assignment.m4 import m4_rankings


def test_candidates_solver_matches_dense() -> None:
    rng = np.random.default_rng(0)
    sims = rng.normal(size=(40, 25))
    sims[:, 3] += 2.0  # hub column -> collisions
    for slack in (0.0, 0.5):
        dense, st_d = solve_chsia(sims, top_k=5, temp=0.3, slack_base=slack)
        idx = np.argsort(-sims, axis=1)[:, :5]
        sparse, st_s = solve_chsia_candidates(idx, np.take_along_axis(sims, idx, axis=1), temp=0.3, slack_base=slack)
        np.testing.assert_array_equal(dense, sparse)
        assert st_d["slack_used_count"] == st_s["slack_used_count"]


def test_candidates_solver_resolves_collision_by_confidence() -> None:
    # Both queries want gallery 7; query 0 is confident, query 1 has a close runner-up (gallery 8).
    idx = np.array([[7, 9], [7, 8]])
    sc = np.array([[5.0, 0.0], [1.0, 0.9]])
    assigned, st = solve_chsia_candidates(idx, sc, temp=0.5, slack_base=0.0)
    assert assigned.tolist() == [7, 8]
    assert st["unique_top1"] == 2
    # Huge regret + tiny slack: query 1 keeps its top-1 via slack instead of yielding.
    assigned, st = solve_chsia_candidates(np.array([[7, 9], [7, 8]]), np.array([[5.0, 0.0], [5.0, 0.0]]),
                                          temp=0.5, slack_base=0.01)
    assert assigned.tolist() == [7, 7] and st["slack_used_count"] >= 1


def _rec(qid: str, gids: list[str], s1: list[float], gt: str) -> dict:
    return {"query_id": qid, "gt_gallery_id": gt, "gt_rank": gids.index(gt) + 1 if gt in gids else 99,
            "candidates": [{"gallery_id": g, "s1_score": s} for g, s in zip(gids, s1)]}


def test_m4_rankings_moves_assignment_to_top_and_keeps_rest() -> None:
    recs = [_rec("a", ["x", "y", "z"], [0.9, 0.5, 0.1], "x"), _rec("b", ["x", "w", "z"], [0.9, 0.8, 0.1], "w")]
    s2 = {("a", "x"): {"logit": 6.0}, ("a", "y"): {"logit": 0.0}, ("a", "z"): {"logit": -3.0},
          ("b", "x"): {"logit": 2.0}, ("b", "w"): {"logit": 1.9}, ("b", "z"): {"logit": -3.0}}
    rk, st = m4_rankings(recs, s2, k=3, w=1.0, k_assign=2, assign_score="logit", temp=1.0, slack_base=0.0)
    assert rk[0] == ["x", "y", "z"]
    assert rk[1] == ["w", "x", "z"]
    assert st["chsia_flips"] == 1 and st["unscored"] == 0
    # M2 + CH-SIA ablation path needs no reranker scores.
    rk2, st2 = m4_rankings(recs, {}, k=3, w=0.0, k_assign=2, assign_score="s1", temp=0.05, slack_base=0.0,
                           use_stage2=False)
    assert sorted(r[0] for r in rk2) == ["w", "x"]
    assert st2["unscored"] == 0
