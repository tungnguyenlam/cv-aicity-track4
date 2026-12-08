"""Unit tests for src/retrieval/ and src/assignment/."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.assignment import PlattCalibrator, compute_normalized_entropy, solve_chsia
from src.eval import export_submission
from src.retrieval import (
    apply_csls_batch,
    apply_dual_softmax,
    apply_qb_norm_streaming,
    build_candidates_records,
    build_sentence_windows,
    chunked_topk_search,
    compute_long_query_sims,
    split_sentences,
)


class _WhitespaceTokenizer:
    """Minimal deterministic tokenizer for unit-testing windowing and head/tail truncation."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._inv: dict[int, str] = {}

    def _id_for(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab) + 1
            self._vocab[tok] = idx
            self._inv[idx] = tok
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self._id_for(tok) for tok in text.strip().split() if tok]
        if add_special_tokens:
            ids.append(0)  # EOS token
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        words = []
        for tid in token_ids:
            if skip_special_tokens and tid == 0:
                continue
            words.append(self._inv.get(tid, "<unk>"))
        return " ".join(words)


def test_split_sentences_and_windows() -> None:
    text = "Person wears a red jacket.   They walk fast! Are they carrying a bag? Yes."
    sents = split_sentences(text)
    assert sents == [
        "Person wears a red jacket.",
        "They walk fast!",
        "Are they carrying a bag?",
        "Yes.",
    ]
    assert split_sentences("   ") == [""]

    tok = _WhitespaceTokenizer()
    # Sentence token counts (+1 EOS): [6, 4, 6, 2]
    windows = build_sentence_windows(text, tok, max_len=10)
    # "Person wears a red jacket. They walk fast!" -> 9 words + 1 EOS = 10 <= 10
    # Adding "Are they carrying a bag?" -> 14 + 1 = 15 > 10 -> flush
    # "Are they carrying a bag? Yes." -> 6 + 1 = 7 <= 10
    assert windows == [
        "Person wears a red jacket. They walk fast!",
        "Are they carrying a bag? Yes.",
    ]
    for w in windows:
        assert len(tok.encode(w, add_special_tokens=True)) <= 10


def test_compute_long_query_sims_modes() -> None:
    tok = _WhitespaceTokenizer()
    # Build deterministic unit-norm embeddings keyed by presence of keywords
    img_embs = np.array(
        [
            [1.0, 0.0, 0.0],  # target for "red"
            [0.0, 1.0, 0.0],  # target for "running"
            [0.0, 0.0, 1.0],  # target for "backpack"
        ],
        dtype=np.float16,
    )

    def encode_fn(texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            words = set(t.lower().replace(".", "").split()[:7])  # max_len=8 -> 7 content tokens + EOS
            vec = np.array(
                [
                    1.0 if "red" in words else 0.1,
                    1.0 if "running" in words else 0.1,
                    1.0 if "backpack" in words else 0.1,
                ],
                dtype=np.float32,
            )
            vec /= np.linalg.norm(vec)
            out.append(vec)
        return np.stack(out, axis=0)

    short_cap = "Person in red coat."  # 4 + 1 = 5 <= 8
    long_cap = "Person in red coat near gate. They are running quickly. Carrying a heavy backpack."  # > 8
    captions = [short_cap, long_cap]

    sims_std = compute_long_query_sims(
        captions, img_embs, tok, encode_fn, mode="standard_64", max_len=8
    )
    sims_ht = compute_long_query_sims(
        captions, img_embs, tok, encode_fn, mode="sliding_head_tail", head_weight=0.75, max_len=8
    )
    sims_sw = compute_long_query_sims(
        captions,
        img_embs,
        tok,
        encode_fn,
        mode="sentence_window_score_mean_max",
        mean_weight=0.7,
        max_len=8,
    )

    assert sims_std.shape == (2, 3)
    assert sims_ht.shape == (2, 3)
    assert sims_sw.shape == (2, 3)

    # Short query is never altered across modes
    np.testing.assert_allclose(sims_ht[0], sims_std[0], atol=1e-6)
    np.testing.assert_allclose(sims_sw[0], sims_std[0], atol=1e-6)

    # Long query recovers tail concepts ("running", "backpack") lost under standard_64 truncation
    assert sims_std[1, 2] < 0.2
    assert sims_ht[1, 2] > sims_std[1, 2]
    assert sims_sw[1, 1] > sims_std[1, 1]
    assert sims_sw[1, 2] > sims_std[1, 2]


def test_qb_norm_streaming_invariance_and_hubness_shapes() -> None:
    rng = np.random.default_rng(7)
    sims = rng.uniform(0.0, 0.4, size=(12, 25)).astype(np.float32)
    qb_sims = rng.uniform(0.0, 0.4, size=(40, 25)).astype(np.float32)
    # Make column 3 a strong hub across the querybank and batch
    sims[:, 3] += 0.35
    qb_sims[:, 3] += 0.35

    for mode in ("csls", "dis"):
        batched = apply_qb_norm_streaming(sims, qb_sims, k=10, alpha=0.5, mode=mode, temp=0.05)
        assert batched.shape == sims.shape
        assert batched.dtype == np.float32
        # Streaming invariance: single-query call == row slice of batch call
        for qi in range(sims.shape[0]):
            single = apply_qb_norm_streaming(
                sims[qi : qi + 1], qb_sims, k=10, alpha=0.5, mode=mode, temp=0.05
            )
            np.testing.assert_allclose(single, batched[qi : qi + 1], rtol=0.0, atol=1e-7)

    csls = apply_csls_batch(sims, k=5, alpha=0.5)
    dsl = apply_dual_softmax(sims, temp=0.02)
    assert csls.shape == sims.shape and csls.dtype == np.float32
    assert dsl.shape == sims.shape and dsl.dtype == np.float32
    # Hub column 3 should be suppressed relative to non-hub columns
    assert float((sims[:, 3] - csls[:, 3]).mean()) > float((sims[:, 0] - csls[:, 0]).mean())


def test_chunked_topk_search_exact_and_candidates_contract(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    q_embs = rng.normal(size=(23, 32)).astype(np.float16)
    g_embs = rng.normal(size=(67, 32)).astype(np.float16)
    q_embs /= np.linalg.norm(q_embs.astype(np.float32), axis=1, keepdims=True).astype(np.float16)
    g_embs /= np.linalg.norm(g_embs.astype(np.float32), axis=1, keepdims=True).astype(np.float16)

    scores_chunked, idx_chunked = chunked_topk_search(q_embs, g_embs, top_k=12, chunk_size=7)

    full_sims = q_embs.astype(np.float32) @ g_embs.astype(np.float32).T
    full_order = np.argsort(-full_sims, axis=1, kind="stable")[:, :12]
    full_scores = np.take_along_axis(full_sims, full_order, axis=1)

    assert scores_chunked.shape == (23, 12)
    assert idx_chunked.shape == (23, 12)
    assert scores_chunked.dtype == np.float32
    assert idx_chunked.dtype == np.int64
    np.testing.assert_array_equal(idx_chunked, full_order)
    np.testing.assert_allclose(scores_chunked, full_scores, atol=1e-6)

    query_ids = [f"Q{i:03d}" for i in range(23)]
    gallery_ids = [f"G{i:04d}" for i in range(67)]
    tok_lens = [70 if i % 3 == 0 else 40 for i in range(23)]
    disagree = np.linspace(0.0, 1.0, 23)

    recs_from_topk = build_candidates_records(
        (scores_chunked, idx_chunked),
        query_ids=query_ids,
        gallery_ids=gallery_ids,
        tok_lens=tok_lens,
        subspace_disagree=disagree,
        top_k=12,
    )
    recs_from_full = build_candidates_records(
        full_sims,
        query_ids=query_ids,
        gallery_ids=gallery_ids,
        tok_lens=tok_lens,
        subspace_disagree=disagree,
        top_k=12,
    )
    assert len(recs_from_topk) == len(recs_from_full) == 23
    for r_t, r_f in zip(recs_from_topk, recs_from_full):
        assert r_t["query_idx"] == r_f["query_idx"]
        assert r_t["query_id"] == r_f["query_id"]
        assert r_t["truncated"] == r_f["truncated"]
        assert r_t["routed"] == r_f["routed"]
        assert r_t["subspace_disagree"] == r_f["subspace_disagree"]
        assert r_t["margin"] == pytest.approx(r_f["margin"], abs=1e-6)
        assert [c["gallery_idx"] for c in r_t["candidates"]] == [
            c["gallery_idx"] for c in r_f["candidates"]
        ]
        assert [c["gallery_id"] for c in r_t["candidates"]] == [
            c["gallery_id"] for c in r_f["candidates"]
        ]
        for c_t, c_f in zip(r_t["candidates"], r_f["candidates"]):
            assert c_t["s1_score"] == pytest.approx(c_f["s1_score"], abs=1e-6)
            assert c_t["s2_score"] is None
    r0 = recs_from_topk[0]
    assert set(r0.keys()) == {
        "query_idx",
        "query_id",
        "margin",
        "subspace_disagree",
        "truncated",
        "routed",
        "candidates",
    }
    assert r0["truncated"] is True
    assert recs_from_topk[1]["truncated"] is False
    assert r0["routed"] is False
    assert len(r0["candidates"]) == 12
    assert set(r0["candidates"][0].keys()) == {"gallery_idx", "gallery_id", "s1_score", "s2_score"}
    assert r0["candidates"][0]["s2_score"] is None
    assert r0["margin"] == pytest.approx(float(scores_chunked[0, 0] - scores_chunked[0, 1]), abs=1e-6)

    # Verify compatibility with src/eval/submission.py
    q_idx_path = tmp_path / "query_index.txt"
    q_idx_path.write_text("\n".join(query_ids) + "\n", encoding="utf-8")
    txt_path, _ = export_submission(
        recs_from_topk, q_idx_path, tmp_path / "sub", topk=10, valid_gallery_ids=gallery_ids
    )
    assert len(txt_path.read_text(encoding="utf-8").splitlines()) == 23


def test_platt_calibrator_fit_monotonic_and_serialize(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    s1_neg = rng.normal(0.10, 0.02, size=100)
    s1_pos = rng.normal(0.22, 0.02, size=100)
    s1_scores = np.concatenate([s1_neg, s1_pos])
    s1_labels = np.concatenate([np.zeros(100), np.ones(100)])

    s2_neg = rng.normal(-2.5, 0.8, size=80)
    s2_pos = rng.normal(2.5, 0.8, size=80)
    s2_scores = np.concatenate([s2_neg, s2_pos])
    s2_labels = np.concatenate([np.zeros(80), np.ones(80)])

    cal = PlattCalibrator()
    cal.fit(s1_scores, s1_labels, source="stage1")
    cal.fit(s2_scores, s2_labels, source="stage2")

    a1, _ = cal.get_params("stage1")
    a2, _ = cal.get_params("stage2")
    assert a1 > 0.0
    assert a2 > 0.0

    grid = np.linspace(0.0, 0.35, 15)
    p1 = cal.predict_proba(grid, source="stage1")
    assert p1.shape == grid.shape
    assert np.all((p1 > 0.0) & (p1 < 1.0))
    assert np.all(np.diff(p1) > 0.0)  # strictly monotonic
    assert cal.predict_proba(0.25, source="stage1") > 0.8
    assert cal.predict_proba(0.05, source="stage1") < 0.2
    assert cal.predict_proba(3.0, source="stage2") > 0.8
    assert cal.predict_proba(-3.0, source="stage2") < 0.2

    # Round-trip via string and file
    json_str = cal.to_json(tmp_path / "platt.json")
    cal_from_str = PlattCalibrator.from_json(json_str)
    cal_from_file = PlattCalibrator.from_json(tmp_path / "platt.json")
    np.testing.assert_allclose(
        cal_from_str.predict_proba(grid, source="stage1"), p1, atol=1e-12
    )
    np.testing.assert_allclose(
        cal_from_file.predict_proba(np.array([-2.0, 0.0, 2.0]), source="stage2"),
        cal.predict_proba(np.array([-2.0, 0.0, 2.0]), source="stage2"),
        atol=1e-12,
    )

    with pytest.raises(ValueError, match="not fitted"):
        cal.predict_proba([0.1], source="unknown")


def test_normalized_entropy_and_chsia_collision_and_priority() -> None:
    h_one_hot = compute_normalized_entropy(np.array([1.0, 0.0, 0.0, 0.0]))
    h_uniform = compute_normalized_entropy(np.array([0.25, 0.25, 0.25, 0.25]))
    assert float(h_one_hot) == pytest.approx(0.0, abs=1e-12)
    assert float(h_uniform) == pytest.approx(1.0, abs=1e-12)

    # 1) Collision elimination on a synthetic matrix with many Top-1 collisions
    sims = np.array(
        [
            [0.95, 0.70, 0.10, 0.05, 0.01],
            [0.90, 0.85, 0.10, 0.05, 0.01],
            [0.88, 0.82, 0.80, 0.05, 0.01],
            [0.86, 0.80, 0.78, 0.75, 0.01],
        ],
        dtype=np.float32,
    )
    assigned, stats = solve_chsia(sims, top_k=5, temp=0.05, entropy_weighted=True, slack_base=0.0)
    assert assigned.shape == (4,)
    assert len(set(assigned.tolist())) == 4
    assert stats["collision_pct"] == 0.0
    assert stats["slack_used_count"] == 0
    assert 0.0 <= stats["mean_entropy"] <= 1.0
    assert stats["solve_ms"] >= 0.0

    # 2) Entropy-weighted priority with EQUAL Top-1 - Top-2 margin (0.05):
    # q0 is confident (low entropy: sharp drop after g1),
    # q1 is ambiguous (high entropy: flat near-ties g2..g5).
    # Both contend for g0 with runner-up g1 -> q0 must keep g0, q1 must yield to g1!
    tie_margin_sims = np.array(
        [
            [0.80, 0.75, 0.10, 0.10, 0.10, 0.10],  # confident over top-2
            [0.80, 0.75, 0.74, 0.73, 0.72, 0.71],  # ambiguous flat tail
            [0.10, 0.10, 0.90, 0.10, 0.10, 0.10],
            [0.10, 0.10, 0.10, 0.90, 0.10, 0.10],
        ],
        dtype=np.float32,
    )
    assigned_ew, _ = solve_chsia(
        tie_margin_sims, top_k=6, temp=0.05, entropy_weighted=True, slack_base=0.0
    )
    assert assigned_ew[0] == 0
    assert assigned_ew[1] == 1

    # 3) Slack behavior:
    # Uncontested queries should never use slack.
    uncontested = np.eye(4, dtype=np.float32) * 0.9 + 0.05
    _, stats_uncontested = solve_chsia(uncontested, top_k=4, slack_base=0.1)
    assert stats_uncontested["slack_used_count"] == 0
    assert stats_uncontested["collision_pct"] == 0.0

    # Contested query with huge drop to Top-2 and small slack_base should take slack rather
    # than paying a huge displacement regret, while confident query resists yielding.
    slack_sims = np.array(
        [
            [0.95, 0.10, 0.05, 0.01],  # low entropy -> high Delta_q
            [0.80, 0.40, 0.39, 0.38],  # higher entropy -> lower Delta_q, big drop 0.80->0.40
        ],
        dtype=np.float32,
    )
    assigned_slack, stats_slack = solve_chsia(
        slack_sims, top_k=4, temp=0.05, entropy_weighted=True, slack_base=0.15
    )
    assert assigned_slack[0] == 0
    assert stats_slack["slack_used_count"] == 1
    assert assigned_slack[1] == 0


def test_edge_cases_small_gallery_and_infeasible_pool() -> None:
    q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float16)
    g = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]], dtype=np.float16)
    scores, idx = chunked_topk_search(q, g, top_k=10, chunk_size=2)
    assert scores.shape == (2, 3)
    assert idx.shape == (2, 3)

    # More queries than gallery columns (n_q=3, n_g=2) -> infeasible 1-to-1 falls back cleanly
    over_sims = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3]], dtype=np.float32)
    assigned, stats = solve_chsia(over_sims, top_k=2, slack_base=0.0)
    assert assigned.shape == (3,)
    assert stats["slack_used_count"] == 1

