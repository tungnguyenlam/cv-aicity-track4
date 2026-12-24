"""CPU tests for the aspect / listwise rerank additions (no model weights needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.rerank.aspect import aspect_query, score_aspect
from src.rerank.fusion import (
    cache_matrix,
    evaluate_order,
    fuse,
    grid_sweep,
    gt_arrays,
    order_from_scores,
    rank_rows,
    ranks_from_order,
    refine_top,
    split_halves,
    zscore_rows,
)
from src.rerank.listwise import ListwiseCache, aggregate_rotations, listwise_matrix, rotations, run_listwise
from src.rerank.qwen_reranker import RerankScoreCache
from src.rerank.query_parse import ParseCache, normalize_parse, parse_json_response


def _queries() -> list[dict]:
    return [
        {"query_id": "0", "caption": "a man in red falls", "gt_id": "b", "gt_rank": 2,
         "ids": ["a", "b", "c"], "s1": [0.9, 0.8, 0.1]},
        {"query_id": "1", "caption": "a woman walks", "gt_id": "z", "gt_rank": 40,
         "ids": ["d", "e", "f"], "s1": [0.5, 0.4, 0.3]},
    ]


def test_gt_arrays_and_exact_rank_outside_topk() -> None:
    pos, rank = gt_arrays(_queries())
    assert pos.tolist() == [1, -1]
    assert rank.tolist() == [2, 40]
    order = np.array([[1, 0, 2], [2, 1, 0]])
    assert ranks_from_order(order, pos, rank).tolist() == [1, 40]
    m = evaluate_order(order, pos, rank)
    assert m["mAP"] == pytest.approx(100 * (1 + 1 / 40) / 2, abs=0.01)
    assert m["R@1"] == 50.0


def test_fuse_z_and_rrf() -> None:
    a = np.array([[3.0, 2.0, 1.0]])
    b = np.array([[0.0, 10.0, 0.0]])
    assert np.allclose(zscore_rows(a).mean(axis=1), 0.0)
    assert rank_rows(a).tolist() == [[1, 2, 3]]
    assert order_from_scores(fuse({"a": a, "b": b}, {"a": 1.0, "b": 0.0}))[0].tolist() == [0, 1, 2]
    assert order_from_scores(fuse({"a": a, "b": b}, {"a": 0.2, "b": 1.0}))[0, 0] == 1
    rrf = fuse({"a": a, "b": b}, {"a": 1.0, "b": 1.0}, method="rrf")
    assert rrf[0, 1] > rrf[0, 2]
    with pytest.raises(KeyError):
        fuse({"a": a}, {"x": 1.0})


def test_refine_top_only_moves_first_n() -> None:
    order = np.array([[0, 1, 2, 3]])
    base = np.array([[4.0, 3.0, 2.0, 1.0]])
    extra = np.array([[0.0, 9.0, np.nan, np.nan]])
    new = refine_top(order, base, extra, weight=5.0, n=2)
    assert new.tolist() == [[1, 0, 2, 3]]


def test_cache_matrix_and_missing(tmp_path) -> None:
    cache = RerankScoreCache(tmp_path / "c.jsonl")
    for gid, lg in (("a", 1.0), ("b", 2.0), ("c", 0.0)):
        cache.put("0", gid, logit=lg)
    q = _queries()[:1]
    assert cache_matrix(q, cache).tolist() == [[1.0, 2.0, 0.0]]
    with pytest.raises(KeyError):
        cache_matrix(_queries(), cache)
    assert np.isnan(cache_matrix(_queries(), cache, allow_missing=True)[1]).all()


def test_grid_sweep_finds_better_weight() -> None:
    qs = _queries()
    pos, rank = gt_arrays(qs)
    mats = {"s1": np.array([q["s1"] for q in qs]), "r": np.array([[0.0, 5.0, 0.0], [1.0, 0.0, 0.0]])}
    rows = grid_sweep(mats, pos, rank, {"s1": [1.0], "r": [0.0, 1.0]}, methods=("z",))
    assert rows[0]["r"] == 1.0 and rows[0]["select"]["R@1"] == 50.0
    a, b = split_halves(11, seed=3)
    assert len(a) + len(b) == 11 and not set(a) & set(b)


def test_parse_json_response_variants() -> None:
    good = 'Sure: ```json\n{"appearance": "man in red", "action": "falls", "scene": "street"}\n```'
    assert parse_json_response(good) == {"appearance": "man in red", "action": "falls", "scene": "street"}
    nested = '{"appearance": {"gender": "child", "hair": "not specified", "clothing": ["blue shirt"]}, "action": "runs"}'
    assert parse_json_response(nested) == {"appearance": "child, blue shirt", "action": "runs", "scene": ""}
    assert parse_json_response('{"appearance": "Unknown.", "action": "N/A"}')["appearance"] == ""
    assert parse_json_response("no json here") is None
    assert parse_json_response('{"appearance": "x", ') is None
    assert parse_json_response("[1, 2]") is None


def test_normalize_parse_falls_back_to_caption() -> None:
    row = normalize_parse({"appearance": "man in red", "action": "", "scene": ""}, "full caption")
    assert row == {"appearance": "man in red", "action": "full caption", "scene": "", "ok": False}
    assert normalize_parse(None, "cap")["appearance"] == "cap"


def test_parse_cache_roundtrip(tmp_path) -> None:
    pc = ParseCache(tmp_path / "p.jsonl")
    pc.put_many([{"query_id": "7", "appearance": "a", "action": "b", "scene": "", "ok": True}])
    again = ParseCache(tmp_path / "p.jsonl")
    assert "7" in again and again.get("7")["action"] == "b"


def test_aspect_query_texts() -> None:
    parse = {"appearance": "man in red", "action": "falls down"}
    assert aspect_query("full", "cap", None) == "cap"
    assert aspect_query("app", "cap", parse) == "man in red"
    assert aspect_query("act", "cap", parse) == "Person: man in red\nAction: falls down"
    with pytest.raises(KeyError):
        aspect_query("app", "cap", None)


def test_rotations_debias_position_bias() -> None:
    rots = rotations(3)
    assert rots == [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    # A model that always prefers position 0 gives equal scores; candidate 2 wins on content.
    lp = np.zeros((3, 3))
    lp[:, 0] = 1.0
    for r, rot in enumerate(rots):
        lp[r, rot.index(2)] += 0.5
    scores = aggregate_rotations(lp, rots)
    assert np.argmax(scores) == 2
    assert scores[0] == pytest.approx(scores[1])


class _FakeScorer:
    def __init__(self) -> None:
        self.rr = SimpleNamespace(model_id="fake")
        self.calls: list[int] = []

    def score_batch(self, queries, images, instruct):
        self.calls.append(len(queries))
        return [float(im.size[0]) for im in images]


def _resolver(gid: str) -> Image.Image:
    return Image.new("RGB", (64 + 32 * (ord(gid[0]) % 3), 64))


def test_score_aspect_resumes_from_cache(tmp_path) -> None:
    cache = RerankScoreCache(tmp_path / "app.jsonl")
    parses = {"0": {"appearance": "x", "action": "y"}, "1": {"appearance": "x", "action": "y"}}
    scorer = _FakeScorer()
    stats = score_aspect(scorer, _queries(), "app", cache, _resolver, parses=parses, batch_size=4, workers=2)
    assert stats["new_pairs"] == 6 and scorer.calls == [4, 2]
    assert len(RerankScoreCache(tmp_path / "app.jsonl")) == 6
    again = score_aspect(scorer, _queries(), "app", cache, _resolver, parses=parses, batch_size=4)
    assert again["new_pairs"] == 0


def test_score_aspect_custom_instruct(tmp_path) -> None:
    seen: list[str] = []

    class _Spy(_FakeScorer):
        def score_batch(self, queries, images, instruct):
            seen.append(instruct)
            return super().score_batch(queries, images, instruct)

    cache = RerankScoreCache(tmp_path / "inst.jsonl")
    score_aspect(_Spy(), _queries(), "full", cache, _resolver, k=2, batch_size=8, instruct="CUSTOM")
    assert seen == ["CUSTOM"] and len(cache) == 4


class _FakeRanker:
    def score(self, caption, images):
        return np.array([float(im.size[0]) for im in images])


def test_run_listwise_and_matrix(tmp_path) -> None:
    qs = _queries()
    order = np.array([[1, 0, 2], [0, 1, 2]])
    cache = ListwiseCache(tmp_path / "lw.jsonl")
    stats = run_listwise(_FakeRanker(), qs, order, 2, cache, _resolver, workers=2)
    assert stats["new_queries"] == 2
    mat = listwise_matrix(qs, order, 2, ListwiseCache(tmp_path / "lw.jsonl"))
    assert np.isnan(mat[0, 2]) and not np.isnan(mat[0, :2]).any()
    with pytest.raises(KeyError):
        listwise_matrix(qs, np.array([[2, 0, 1], [0, 1, 2]]), 2, cache)
