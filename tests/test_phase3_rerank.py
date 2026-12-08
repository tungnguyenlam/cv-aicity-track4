"""Fast CPU unit tests for Phase 3 Pillar 2 (src/rerank/)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from PIL import Image

from src.eval.submission import export_submission, load_gallery_ids_from_zip, validate_submission
from src.rerank import (
    QwenVLReranker,
    RerankScoreCache,
    ZipImageResolver,
    apply_rerank_fusion,
    compute_subspace_disagreement,
    rerank_routed_candidates,
    route_candidates,
    sweep_routing_budgets,
)
from src.rerank.qwen_reranker import main as qwen_reranker_cli_main
from src.retrieval.search import build_candidates_records


def _make_record(
    query_idx: int,
    query_id: str,
    gallery_ids: list[str],
    s1_scores: list[float],
    *,
    disagree: float | None = 0.0,
    truncated: bool = False,
) -> dict:
    margin = float(s1_scores[0] - s1_scores[1]) if len(s1_scores) >= 2 else 0.0
    return {
        "query_idx": query_idx,
        "query_id": query_id,
        "margin": margin,
        "subspace_disagree": disagree,
        "truncated": truncated,
        "routed": False,
        "candidates": [
            {
                "gallery_idx": idx,
                "gallery_id": gid,
                "s1_score": float(score),
                "s2_score": None,
            }
            for idx, (gid, score) in enumerate(zip(gallery_ids, s1_scores))
        ],
    }


def test_compute_subspace_disagreement_exact_jaccard() -> None:
    sims_app = np.array(
        [
            [0.9, 0.8, 0.7, 0.6, 0.5, 0.1],  # top3: {0, 1, 2}
            [0.9, 0.8, 0.7, 0.1, 0.2, 0.3],  # top3: {0, 1, 2}
            [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],  # top3: {0, 1, 2}
        ],
        dtype=np.float32,
    )
    sims_act = np.array(
        [
            [0.8, 0.9, 0.7, 0.1, 0.2, 0.3],  # top3: {1, 0, 2} -> inter=3, union=3 -> 0.0
            [0.1, 0.2, 0.3, 0.9, 0.8, 0.7],  # top3: {3, 4, 5} -> inter=0, union=6 -> 1.0
            [0.9, 0.1, 0.2, 0.8, 0.7, 0.3],  # top3: {0, 3, 4} -> inter=1, union=5 -> 0.8
        ],
        dtype=np.float32,
    )
    disagree = compute_subspace_disagreement(sims_app, sims_act, top_k=3)
    assert disagree.shape == (3,)
    assert disagree[0] == pytest.approx(0.0, abs=1e-9)
    assert disagree[1] == pytest.approx(1.0, abs=1e-9)
    assert disagree[2] == pytest.approx(1.0 - 1.0 / 5.0, abs=1e-9)

    with pytest.raises(ValueError, match="shape mismatch"):
        compute_subspace_disagreement(sims_app[:, :4], sims_act, top_k=3)
    with pytest.raises(ValueError, match="top_k"):
        compute_subspace_disagreement(sims_app, sims_act, top_k=0)


def test_router_triggers_independently_and_combined() -> None:
    # Distinct margins: [0.02, 0.10, 0.20, 0.30, 0.40, 0.50] -> median = 0.25
    # Distinct Top-1s initially except Q3 and Q4 collide on G30
    base_records = [
        _make_record(0, "Q0", ["G00", "G01", "G02"], [0.90, 0.88, 0.50], disagree=0.1, truncated=False),
        _make_record(1, "Q1", ["G10", "G11", "G12"], [0.90, 0.80, 0.50], disagree=0.5, truncated=False),
        _make_record(2, "Q2", ["G20", "G21", "G22"], [0.90, 0.70, 0.50], disagree=0.1, truncated=True),
        _make_record(3, "Q3", ["G30", "G31", "G32"], [0.90, 0.60, 0.50], disagree=0.1, truncated=False),
        _make_record(4, "Q4", ["G30", "G41", "G42"], [0.90, 0.50, 0.40], disagree=0.1, truncated=False),
        _make_record(5, "Q5", ["G50", "G51", "G52"], [0.90, 0.40, 0.30], disagree=0.1, truncated=True),
    ]
    snapshot = copy.deepcopy(base_records)

    # 1. Trigger 1 only (tau_margin=0.20 -> Q_0.20 = 0.10 -> Q0, Q1)
    r1, s1 = route_candidates(
        base_records,
        tau_margin=0.20,
        disagree_threshold=1.1,
        use_collision_trigger=False,
        use_truncation_trigger=False,
    )
    assert base_records == snapshot  # caller input not mutated
    assert [r["routed"] for r in r1] == [True, True, False, False, False, False]
    assert r1[0]["route_reasons"] == ["low_margin"]
    assert s1["trigger_counts"]["low_margin"] == 2

    # 2. Trigger 2 only (subspace_disagree >= 0.4 -> Q1)
    r2, s2 = route_candidates(
        base_records,
        tau_margin=0.0,
        disagree_threshold=0.4,
        use_collision_trigger=False,
        use_truncation_trigger=False,
    )
    assert [r["routed"] for r in r2] == [False, True, False, False, False, False]
    assert r2[1]["route_reasons"] == ["subspace_disagree"]
    assert s2["trigger_counts"]["subspace_disagree"] == 1

    # 3a. Trigger 3 collision only (Q3, Q4 collide on G30)
    r3a, s3a = route_candidates(
        base_records,
        tau_margin=0.0,
        disagree_threshold=1.1,
        use_collision_trigger=True,
        use_truncation_trigger=False,
    )
    assert [r["routed"] for r in r3a] == [False, False, False, True, True, False]
    assert r3a[3]["route_reasons"] == ["top1_collision"]
    assert s3a["trigger_counts"]["top1_collision"] == 2

    # 3b. Trigger 3 truncation only (truncated=True & margin <= median 0.25 -> Q2 only, not Q5)
    r3b, s3b = route_candidates(
        base_records,
        tau_margin=0.0,
        disagree_threshold=1.1,
        use_collision_trigger=False,
        use_truncation_trigger=True,
    )
    assert [r["routed"] for r in r3b] == [False, False, True, False, False, False]
    assert r3b[2]["route_reasons"] == ["truncated_low_margin"]
    assert s3b["trigger_counts"]["truncated_low_margin"] == 1

    # 4. Combined triggers
    r_all, s_all = route_candidates(
        base_records,
        tau_margin=0.20,
        disagree_threshold=0.4,
        use_collision_trigger=True,
        use_truncation_trigger=True,
    )
    assert [r["routed"] for r in r_all] == [True, True, True, True, True, False]
    assert s_all["routed_count"] == 5


def test_router_streaming_invariance_and_budget_cap() -> None:
    records = [
        _make_record(0, "Q0", ["G_SHARED", "G1"], [0.90, 0.86], disagree=0.2, truncated=False),  # margin 0.04
        _make_record(1, "Q1", ["G_SHARED", "G2"], [0.90, 0.82], disagree=0.6, truncated=False),  # margin 0.08
        _make_record(2, "Q2", ["G3", "G4"], [0.90, 0.81], disagree=0.1, truncated=True),         # margin 0.09
        _make_record(3, "Q3", ["G5", "G6"], [0.90, 0.60], disagree=0.1, truncated=True),         # margin 0.30
    ]

    # Streaming must ignore collisions and batch quantiles so single-query == batch-order
    batch_stream, stats_stream = route_candidates(
        records,
        streaming=True,
        margin_threshold=0.05,
        disagree_threshold=0.4,
        use_collision_trigger=True,
        use_truncation_trigger=True,
    )
    assert stats_stream["median_margin"] is None
    assert stats_stream["trigger_counts"]["top1_collision"] == 0
    assert [r["routed"] for r in batch_stream] == [True, True, True, False]
    assert batch_stream[0]["route_reasons"] == ["low_margin"]
    assert batch_stream[1]["route_reasons"] == ["subspace_disagree"]
    assert batch_stream[2]["route_reasons"] == ["truncated_low_margin"]

    # Query-independence invariance: evaluating each record alone gives identical decision
    augmented = records + [
        _make_record(4, "Q_OUTLIER", ["G_SHARED", "G9"], [0.99, 0.01], disagree=0.9, truncated=True)
    ]
    aug_stream, _ = route_candidates(
        augmented,
        streaming=True,
        margin_threshold=0.05,
        disagree_threshold=0.4,
        use_collision_trigger=True,
        use_truncation_trigger=True,
    )
    for qi, rec in enumerate(records):
        solo, _ = route_candidates(
            [rec],
            streaming=True,
            margin_threshold=0.05,
            disagree_threshold=0.4,
            use_collision_trigger=True,
            use_truncation_trigger=True,
        )
        assert solo[0]["routed"] == batch_stream[qi]["routed"] == aug_stream[qi]["routed"]
        assert solo[0]["route_reasons"] == batch_stream[qi]["route_reasons"] == aug_stream[qi]["route_reasons"]

    # Budget cap enforcement: cap 0.50 on 4 queries -> at most 2 routed, prioritizing hardest
    capped, cap_stats = route_candidates(
        records,
        tau_margin=1.0,
        disagree_threshold=0.4,
        use_collision_trigger=True,
        use_truncation_trigger=True,
        streaming=False,
        budget_cap=0.50,
    )
    assert cap_stats["pre_cap_routed_count"] == 4
    assert cap_stats["routed_count"] == 2
    assert sum(1 for r in capped if r["routed"]) == 2
    # Q1 has collision + disagreement (hardness > 1.6), Q0 has collision + low margin
    assert capped[1]["routed"] is True
    assert capped[0]["routed"] is True


def test_sweep_routing_budgets_monotonicity() -> None:
    rng = np.random.default_rng(7)
    n_q, n_g = 20, 30
    sims_app = rng.normal(0.0, 1.0, size=(n_q, n_g)).astype(np.float32)
    sims_act = rng.normal(0.0, 1.0, size=(n_q, n_g)).astype(np.float32)
    disagree = compute_subspace_disagreement(sims_app, sims_act, top_k=5)
    records = build_candidates_records(
        sims_app,
        query_ids=[f"Q{i:02d}" for i in range(n_q)],
        gallery_ids=[f"G{j:03d}" for j in range(n_g)],
        tok_lens=[70 if i % 4 == 0 else 30 for i in range(n_q)],
        subspace_disagree=disagree,
        top_k=12,
    )

    budgets = (0.20, 0.30, 0.35, 0.50, 1.00)
    sweep = sweep_routing_budgets(records, budgets=budgets, top_k=12)
    assert [entry["budget"] for entry in sweep] == list(budgets)

    counts = [entry["routed_count"] for entry in sweep]
    passes = [entry["estimated_rerank_passes"] for entry in sweep]
    assert counts == [4, 6, 7, 10, 20]
    assert all(c1 <= c2 for c1, c2 in zip(counts, counts[1:]))
    assert all(p1 <= p2 for p1, p2 in zip(passes, passes[1:]))
    assert passes[-1] == 20 * 12


def test_cache_persistence_and_resumable_rerank(tmp_path: Path) -> None:
    cache_path = tmp_path / "rerank_cache.jsonl"
    records = [
        _make_record(0, "Q0", ["G0", "G1", "G2"], [0.80, 0.78, 0.50], disagree=0.6),
        _make_record(1, "Q1", ["G3", "G4", "G5"], [0.95, 0.40, 0.20], disagree=0.0),
    ]
    routed, _ = route_candidates(
        records,
        tau_margin=0.0,
        disagree_threshold=0.4,
        use_collision_trigger=False,
        use_truncation_trigger=False,
    )
    assert [r["routed"] for r in routed] == [True, False]

    captions = {"Q0": "person in red coat walking", "Q1": "person sitting"}
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    images = {}
    for gid in ("G0", "G1", "G2", "G3", "G4", "G5"):
        p = img_dir / f"{gid}.jpg"
        Image.new("RGB", (64, 96), color=(100, 120, 140)).save(p)
        images[gid] = p

    score_map = {
        ("Q0", "G0"): 0.5,
        ("Q0", "G1"): 3.2,  # promotes G1 to Top-1
        ("Q0", "G2"): -1.0,
    }
    calls: list[tuple[str, str]] = []

    class MockScorer:
        model_id = "mock-qwen3-vl-reranker-2b"

        def score_pair(self, caption: str, image_or_path: Path) -> dict:
            gid = image_or_path.stem
            qid = "Q0" if "red coat" in caption else "Q1"
            calls.append((qid, gid))
            logit = score_map[(qid, gid)]
            return {
                "logit": logit,
                "yes_logit": logit + 1.0,
                "no_logit": 1.0,
                "model_id": self.model_id,
            }

    scorer = MockScorer()

    # Run 1: scores 3 pairs for routed Q0 only (skips unrouted Q1)
    out1, stats1 = rerank_routed_candidates(
        routed,
        captions_by_id=captions,
        image_resolver=images,
        scorer=scorer,
        cache_path=cache_path,
        top_k=12,
        blend_weight=1.0,
    )
    assert len(calls) == 3
    assert stats1["scored_new_pairs"] == 3
    assert stats1["skipped_cached_pairs"] == 0
    assert stats1["top1_flip_count"] == 1
    assert out1[0]["candidates"][0]["gallery_id"] == "G1"
    assert out1[1]["candidates"][0]["s2_score"] is None

    # Verify JSONL cache reload persistence
    reloaded = RerankScoreCache(cache_path)
    assert len(reloaded) == 3
    assert reloaded.get("Q0", "G1")["logit"] == pytest.approx(3.2)
    assert reloaded.get("Q0", "G1")["model_id"] == "mock-qwen3-vl-reranker-2b"

    # Run 2 on same cache_path: zero mock scorer calls!
    calls.clear()
    out2, stats2 = rerank_routed_candidates(
        routed,
        captions_by_id=captions,
        image_resolver=images,
        scorer=scorer,
        cache_path=cache_path,
        top_k=12,
        blend_weight=1.0,
    )
    assert len(calls) == 0
    assert stats2["scored_new_pairs"] == 0
    assert stats2["skipped_cached_pairs"] == 3
    assert [c["gallery_id"] for c in out2[0]["candidates"]] == ["G1", "G0", "G2"]


def test_apply_rerank_fusion_blend_weights_and_submission_compat(tmp_path: Path) -> None:
    gallery_ids = [f"G{i:03d}" for i in range(12)]
    records = [
        # Q0 routed: Stage-1 strongly prefers G000 over G001 (0.95 vs 0.60),
        # while Stage-2 slightly prefers G001 (logit 1.2 vs 1.0).
        _make_record(
            0,
            "Q0",
            gallery_ids,
            [0.95, 0.60] + [0.10 - 0.005 * i for i in range(10)],
            disagree=0.8,
        ),
        # Q1 unrouted: must stay untouched
        _make_record(
            1,
            "Q1",
            list(reversed(gallery_ids)),
            [0.99, 0.50] + [0.10 - 0.005 * i for i in range(10)],
            disagree=0.0,
        ),
    ]
    records[0]["routed"] = True
    records[1]["routed"] = False

    cache = RerankScoreCache(tmp_path / "fusion_cache.jsonl")
    for idx, gid in enumerate(gallery_ids):
        if idx == 0:
            logit = 1.0
        elif idx == 1:
            logit = 1.2
        else:
            logit = -2.0 - 0.1 * idx
        cache.put("Q0", gid, logit=logit, model_id="mock")

    # Pure reranker (blend_weight=1.0) -> G001 flips to Top-1
    pure_out, pure_stats = apply_rerank_fusion(records, cache, blend_weight=1.0)
    assert pure_out[0]["candidates"][0]["gallery_id"] == "G001"
    assert pure_stats["top1_flip_count"] == 1
    assert pure_stats["top1_flip_rate"] == pytest.approx(1.0)
    assert pure_stats["cache_hits"] == 12
    assert pure_stats["missing_pairs"] == 0
    assert pure_out[1] == records[1]

    # Balanced blend (blend_weight=0.5) -> huge Stage-1 gap keeps G000 at Top-1
    blend_out, blend_stats = apply_rerank_fusion(records, cache, blend_weight=0.5)
    assert blend_out[0]["candidates"][0]["gallery_id"] == "G000"
    assert blend_stats["top1_flip_count"] == 0

    # Downstream submission export & validation compatibility
    q_idx_path = tmp_path / "query_index.txt"
    q_idx_path.write_text("Q0\nQ1\n", encoding="utf-8")
    gal_zip = tmp_path / "gallery.zip"
    with ZipFile(gal_zip, "w") as zf:
        for gid in gallery_ids:
            zf.writestr(f"gallery/{gid}.jpg", b"fake")

    valid_ids = load_gallery_ids_from_zip(gal_zip)
    txt_path, zip_path = export_submission(
        pure_out,
        query_index_path=q_idx_path,
        out_dir=tmp_path / "sub",
        valid_gallery_ids=valid_ids,
    )
    report = validate_submission(zip_path, query_index_path=q_idx_path, valid_gallery_ids=valid_ids)
    assert report["valid"] is True
    lines = txt_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("G001 G000 ")
    assert lines[1].startswith("G011 G010 ")


def test_qwen_reranker_mocked_forward_and_cli_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_messages: list[list[dict]] = []

    class _FakeInputs(dict):
        def to(self, device: torch.device) -> _FakeInputs:
            return self

    class _FakeProcessor:
        def apply_chat_template(
            self,
            msgs: list[dict],
            tokenize: bool,
            add_generation_prompt: bool,
            return_dict: bool,
            return_tensors: str,
        ) -> _FakeInputs:
            captured_messages.append(msgs)
            return _FakeInputs({"input_ids": torch.tensor([[1, 2, 3]])})

    class _FakeBackbone:
        def __call__(self, **kwargs: object) -> SimpleNamespace:
            # Hidden state shape [1, 3, 4]; last token = [1.0, 1.0, 1.0, 1.0]
            return SimpleNamespace(last_hidden_state=torch.ones(1, 3, 4))

    w_yes = torch.tensor([1.5, 0.5, 0.0, 0.0])  # dot = 2.0
    w_no = torch.tensor([0.5, 0.0, 0.0, 0.0])   # dot = 0.5 -> logit diff = 1.5
    reranker = QwenVLReranker(
        device="cpu",
        dtype="float32",
        processor=_FakeProcessor(),
        backbone=_FakeBackbone(),
        w_yes=w_yes,
        w_no=w_no,
    )

    im = Image.new("RGB", (512, 256), color=(10, 20, 30))
    res = reranker.score_pair("person running", im)
    assert res["yes_logit"] == pytest.approx(2.0)
    assert res["no_logit"] == pytest.approx(0.5)
    assert res["logit"] == pytest.approx(1.5)
    assert res["prob"] == pytest.approx(1.0 / (1.0 + np.exp(-1.5)), abs=1e-6)
    assert len(captured_messages) == 1
    user_parts = captured_messages[0][1]["content"]
    assert user_parts[0]["text"].startswith("<Instruct>: ")
    assert user_parts[2]["text"] == "person running"
    assert user_parts[4]["image"].size == (384, 192)

    # Test CLI end-to-end with gallery.zip (selective read) and pre-populated cache/mock scorer
    gallery_ids = ["G0", "G1", "G2"]
    gal_zip = tmp_path / "gallery.zip"
    with ZipFile(gal_zip, "w") as zf:
        for idx, gid in enumerate(gallery_ids):
            buf_path = tmp_path / f"{gid}.jpg"
            Image.new("RGB", (80, 120), color=(idx * 40, 50, 50)).save(buf_path)
            zf.write(buf_path, arcname=f"gallery/{gid}.jpg")

    with ZipImageResolver(gal_zip) as zr:
        loaded_img = zr("G1")
        assert isinstance(loaded_img, Image.Image)

    cands_path = tmp_path / "candidates.json"
    cands_path.write_text(
        json.dumps([_make_record(0, "Q0", gallery_ids, [0.9, 0.89, 0.2], disagree=0.7)]),
        encoding="utf-8",
    )
    qtext_path = tmp_path / "query_text.json"
    qtext_path.write_text(json.dumps({"query_index": "Q0", "caption": "person walking"}) + "\n")
    cache_path = tmp_path / "cli_cache.jsonl"
    out_cands = tmp_path / "out_candidates.json"

    monkeypatch.setattr("src.rerank.qwen_reranker.QwenVLReranker", lambda **kw: reranker)
    summary = qwen_reranker_cli_main(
        [
            "--candidates",
            str(cands_path),
            "--query-text",
            str(qtext_path),
            "--gallery-zip",
            str(gal_zip),
            "--cache-jsonl",
            str(cache_path),
            "--out-candidates",
            str(out_cands),
            "--top-k",
            "3",
        ]
    )
    assert summary["rerank"]["scored_new_pairs"] == 3
    assert out_cands.is_file()
    assert cache_path.is_file()
