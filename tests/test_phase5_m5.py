"""Tests for M5: price-adjusted ranking and prefix-cache position ids."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.assignment.price_rank import column_index, image_prices, price_adjusted_scores
from src.rerank.prefix_reranker import suffix_position_ids


def test_uncontested_images_are_free_and_order_is_kept() -> None:
    s = np.array([[3.0, 1.0, 0.0], [2.0, 1.5, 0.0]])
    ids = [["a", "b", "c"], ["d", "e", "f"]]
    np.testing.assert_allclose(price_adjusted_scores(s, ids), s)


def test_contested_image_moves_down_only_for_the_weaker_claim() -> None:
    # Both want x. Query 0 has no alternative; query 1's runner-up is close.
    s = np.array([[5.0, 0.0, -1.0], [5.0, 4.8, -1.0]])
    ids = [["x", "a", "b"], ["x", "y", "c"]]
    r = price_adjusted_scores(s, ids, temp=0.3)
    assert r[0].argmax() == 0 and r[1].argmax() == 1


def test_claimed_image_leaves_rank2_as_well() -> None:
    # Query 1 is sure about y; x (owned by queries 0 and 2) must fall below z for query 1: CH-SIA cannot do this.
    s = np.array([[9.0, 0.0, -5.0], [5.0, 3.0, 2.9], [9.0, 8.9, 0.0]])
    ids = [["x", "a", "b"], ["y", "x", "z"], ["x", "w", "c"]]
    r = price_adjusted_scores(s, ids, temp=0.3)
    assert np.argsort(-r[1]).tolist() == [0, 2, 1]


def test_column_loads_respect_capacity_and_shift_invariance() -> None:
    rng = np.random.default_rng(0)
    n_q, k = 60, 10
    s = rng.normal(size=(n_q, k))
    ids = [[str(x) for x in rng.choice(80, size=k, replace=False)] for _ in range(n_q)]
    cols, n = column_index(ids)
    lam, p = image_prices(s, cols, n, temp=0.3, n_iter=5000, tol=1e-10)
    load = np.bincount(cols.ravel(), weights=p.ravel(), minlength=n)
    assert load.max() <= 1.0 + 1e-3 and (lam >= 0).all()
    assert np.all((lam < 1e-6) | (np.abs(load - 1.0) < 1e-3))  # complementary slackness
    lam2, _ = image_prices(s + rng.normal(size=(n_q, 1)) * 50, cols, n, temp=0.3, n_iter=5000, tol=1e-10)
    np.testing.assert_allclose(lam, lam2, atol=1e-6)


def test_bad_input_is_rejected() -> None:
    with pytest.raises(ValueError):
        image_prices(np.array([[np.nan]]), np.array([[0]]), 1)
    with pytest.raises(ValueError):
        image_prices(np.array([[1.0]]), np.array([[0]]), 1, temp=0.0)


def test_suffix_positions_match_hf_rope_index() -> None:
    from transformers import Qwen3VLConfig, Qwen3VLModel

    cfg = Qwen3VLConfig()
    fake = type("M", (), {"config": cfg})()
    p = 7
    grids = torch.tensor([[1, 22, 42], [1, 30, 40]])
    rows = []
    for _, h, w in grids.tolist():
        rows.append([5] * p + [cfg.vision_start_token_id] + [cfg.image_token_id] * (h * w // 4) + [6] * 5)
    s = max(map(len, rows))
    ids = torch.tensor([r + [0] * (s - len(r)) for r in rows])
    mask = torch.tensor([[1] * len(r) + [0] * (s - len(r)) for r in rows])
    ref, _ = Qwen3VLModel.get_rope_index(fake, ids, grids, None, mask)
    mine = suffix_position_ids(s - p, p, grids, 2)
    for i in range(2):
        m = mask[i, p:].bool()
        assert torch.equal(ref[:, i, p:][:, m], mine[:, i][:, m])


def _tiny_reranker():
    """Random 2-layer Qwen3-VL with the real processor: checks the caching algebra without the 4 GB weights."""
    transformers = pytest.importorskip("transformers")
    from src.rerank.qwen_reranker import QwenVLReranker

    try:
        from huggingface_hub import snapshot_download

        # A local folder avoids a transformers 4.57 crash on Hub repos with additional_chat_templates/.
        path = snapshot_download("Qwen/Qwen3-VL-Reranker-2B", allow_patterns=["*.json", "*.txt", "*.jinja"])
        proc = transformers.AutoProcessor.from_pretrained(path, padding_side="left")
    except Exception as exc:  # noqa: BLE001 - offline machine
        pytest.skip(f"processor unavailable: {exc}")
    cfg = transformers.Qwen3VLConfig(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, vocab_size=151936,
                         rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2], "mrope_interleaved": True}),
        vision_config=dict(hidden_size=32, intermediate_size=64, depth=3, num_heads=2, out_hidden_size=64,
                           deepstack_visual_indexes=[0, 1]),
    )
    torch.manual_seed(0)
    model = transformers.Qwen3VLModel(cfg).eval()
    return QwenVLReranker(model_id="tiny", dtype="float32", device="cpu", max_side=384, processor=proc,
                          backbone=model, w_yes=torch.randn(64), w_no=torch.randn(64))


def test_prefix_cache_matches_full_forward() -> None:
    from PIL import Image

    from src.rerank.prefix_reranker import score_query

    rr = _tiny_reranker()
    rng = np.random.default_rng(0)
    sizes = [(663, 361), (320, 240), (361, 663), (663, 361), (200, 200)]
    ims = [Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)) for w, h in sizes]
    cap = "A man in a red jacket falls off a bicycle near a tree."
    ref = [r["logit"] for r in rr.score_batch([cap] * len(ims), ims)]
    from src.rerank.prefix_reranker import build_query_batch, score_query_batch

    batch = build_query_batch(rr, cap, ims)
    for max_tokens in (10**6, 13000, 400):  # one forward, length buckets, one row per forward
        got = [r["logit"] for r in score_query_batch(rr, batch, max_tokens=max_tokens)]
        np.testing.assert_allclose(got, ref, atol=2e-4)
    np.testing.assert_allclose([r["logit"] for r in score_query(rr, cap, ims)], ref, atol=2e-4)
    assert np.std(ref) > 1e-2  # the images do change the score


def test_pool_and_decision_layer_end_to_end() -> None:
    from src.rerank.m5 import paired_ci, rank_all, ranks_of, score_matrices
    from src.retrieval.pool import build_pool

    rng = np.random.default_rng(1)
    n_q, n_g = 40, 200
    sig = np.zeros((n_q, n_g))
    sig[np.arange(n_q), np.arange(n_q)] = 3.0
    sims = {"m2": sig + rng.normal(size=sig.shape), "qwen": sig + rng.normal(size=sig.shape)}
    gids = [f"g{i}" for i in range(n_g)]
    qids = [str(i) for i in range(n_q)]
    recs = build_pool(sims, {"m2": 0.5, "qwen": 0.5}, qids, ["Cap"] * n_q, gids, 20, np.arange(n_q))
    for r in recs:  # stored rank and list position agree
        pos = [c["gallery_id"] for c in r["candidates"]]
        assert r["gt_rank"] == (pos.index(r["gt_gallery_id"]) + 1 if r["gt_gallery_id"] in pos else r["gt_rank"])
    cache = {(r["query_id"], c["gallery_id"]): {"logit": 4.0 * (c["gallery_id"] == r["gt_gallery_id"]) + rng.normal()}
             for r in recs for c in r["candidates"]}
    mats = score_matrices(recs, {"rr": cache}, 20)
    ids = [[c["gallery_id"] for c in r["candidates"]] for r in recs]
    base = dict(w=0.8, weights={"rr": 1.0}, strength=0.0, final=False)
    r0 = ranks_of(rank_all(mats, ids, base), recs, ids)
    full = rank_all(mats, ids, {**base, "strength": 1.0, "temp": 0.3, "none_margin": 3.0, "final": True})
    assert np.array_equal(np.sort(full, axis=1), np.tile(np.arange(20), (n_q, 1)))  # permutations only
    r1 = ranks_of(full, recs, ids)
    assert (1 / r1).mean() >= (1 / r0).mean() - 1e-9
    d, lo, hi = paired_ci(r0, r1)
    assert lo <= d <= hi
    with pytest.raises(KeyError):
        score_matrices(recs, {"rr": {}}, 20)
    # second pass: sees only two candidates per query, prefers the truth, leaves unseen pairs untouched
    from src.rerank.m5 import partial_matrix

    seen = [{ids[i][0], ids[i][1]} for i in range(n_q)]
    good = {(r["query_id"], g): {"logit": float(g == r["gt_gallery_id"])} for r, x in zip(recs, seen) for g in x}
    mats["b"] = partial_matrix(recs, good, 20, seen)
    assert np.isfinite(mats["b"]).sum() == 2 * n_q
    r2 = ranks_of(rank_all(mats, ids, {**base, "refine": {"b": 0.5}}), recs, ids)
    assert (1 / r2).mean() >= (1 / r0).mean()
    assert np.array_equal(rank_all(mats, ids, {**base, "refine": {}}), rank_all(mats, ids, base))


def test_chunk_plan_covers_every_candidate_once_and_cuts_padding() -> None:
    from src.rerank.prefix_reranker import plan_chunks

    rng = np.random.default_rng(0)
    lengths = rng.choice([51, 90, 150, 340, 580], size=50).tolist()
    chunks = plan_chunks(lengths, prefix_len=190, max_tokens=13000)
    assert sorted(i for c in chunks for i in c) == list(range(50))
    assert all(len(c) * (190 + max(lengths[i] for i in c)) <= 13000 for c in chunks)
    padded = sum(len(c) * max(lengths[i] for i in c) for c in chunks)
    assert sum(lengths) / padded > 0.75
    assert plan_chunks([580], 190, 100) == [[0]]  # an oversized row still runs alone
