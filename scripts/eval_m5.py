"""M5 offline evaluation on ucc and PAB2026 export (CPU).

    python scripts/eval_m5.py sweep  --out-dir runs/m5 --cache rr8=runs/m5/rr8b_ucc.jsonl --cache rr2=...
    python scripts/eval_m5.py export --out-dir runs/m5 --cache rr8=runs/m5/rr8b_pab2026.jsonl --name m5

Protocol: every choice is made on ucc half A; half B is only reported. PAB2026 outputs are never used to choose
anything (challenge rule), ``export`` just applies the config frozen by ``sweep``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.assignment.m4 import m4_rankings  # noqa: E402
from src.rerank.fusion import metrics_from_ranks, split_halves  # noqa: E402
from src.rerank.m5 import paired_ci, partial_matrix, rank_all, ranks_of, score_matrices  # noqa: E402
from src.rerank.qwen_reranker import RerankScoreCache  # noqa: E402
from src.rerank.sweep import gt_rank_after  # noqa: E402

M4 = dict(k=20, w=0.7, k_assign=10, assign_score="fused", temp=0.3, slack_base=3.0)  # submitted M4 config


def load_caches(specs: list[str]) -> dict[str, dict]:
    out = {}
    for s in specs:
        name, _, path = s.partition("=")
        out[name] = RerankScoreCache(path)._entries
    return out


def m4_ranks(a: argparse.Namespace, n: int) -> np.ndarray | None:
    """The team's submitted M4 rule on the same queries: exactly the candidates in the team's 2B K20 cache."""
    if not a.m4_cache:
        return None
    sims = np.load(Path(a.out_dir) / "m2_ucc.npy")
    gids = [str(g) for g in np.load(Path(a.out_dir) / "emb_ucc.npz")["gids"]]
    col = {g: j for j, g in enumerate(gids)}
    s2 = RerankScoreCache(a.m4_cache)._entries
    cands: dict[str, list[str]] = {}
    for q, g in s2:
        cands.setdefault(q, []).append(g)
    recs = []
    for i in range(n):
        own = sorted(cands[str(i)], key=lambda g: -sims[i, col[g]])[: M4["k"]]
        recs.append({"query_id": str(i), "gt_gallery_id": gids[i],
                     # a GT the team never scored cannot rank above the K20 list
                     "gt_rank": max(int((sims[i] > sims[i, i]).sum()) + 1, len(own) + 1),
                     "candidates": [{"gallery_id": g, "s1_score": float(sims[i, col[g]])} for g in own]})
    rk, st = m4_rankings(recs, s2, **M4)
    if st["unscored"]:
        raise RuntimeError(f"{st['unscored']} queries unscored in the M4 baseline")
    return np.array([gt_rank_after(r, x) for r, x in zip(recs, rk)])


def pick(rows: list[dict]) -> dict:
    """Best half-A mAP; among configs within 0.1 of it, the simplest (fewest rerankers, then smallest strength)."""
    top = max(r["A"]["mAP"] for r in rows)
    near = [r for r in rows if r["A"]["mAP"] >= top - 0.1]
    return min(near, key=lambda r: (sum(v > 0 for v in r["cfg"]["weights"].values()), r["cfg"]["strength"],
                                    -r["A"]["mAP"]))


def add_refiners(a: argparse.Namespace, mats: dict, recs: list[dict], name: str) -> list[str]:
    """Load second-pass caches (``--refine name=path``) aligned with pool_<name>@top.json."""
    if not a.refine:
        return []
    top = json.loads((Path(a.out_dir) / f"pool_{name}@top.json").read_text())["records"]
    seen = [{c["gallery_id"] for c in r["candidates"]} for r in top]
    caches = load_caches(a.refine)
    for n, c in caches.items():
        mats[n] = partial_matrix(recs, c, a.k, seen)
    return list(caches)


def sweep(a: argparse.Namespace) -> None:
    out = Path(a.out_dir)
    recs = json.loads((out / "pool_ucc.json").read_text())["records"]
    caches = load_caches(a.cache)
    mats = score_matrices(recs, caches, a.k)
    ids = [[c["gallery_id"] for c in r["candidates"][: a.k]] for r in recs]
    A, B = split_halves(len(recs))
    names = list(caches)
    mixes = [{n: 1.0} for n in names]
    if len(names) == 2:
        mixes += [{names[0]: 1 - x, names[1]: x} for x in (0.2, 0.35, 0.5)]
    rows = []

    def add(stage: str, cfg: dict) -> dict:
        r = ranks_of(rank_all(mats, ids, cfg), recs, ids)
        row = {"stage": stage, "cfg": cfg, "A": metrics_from_ranks(r[A]), "B": metrics_from_ranks(r[B]), "_r": r}
        rows.append(row)
        return row

    ladder = [("pool", {"r": np.array([x["gt_rank"] for x in recs])})]
    base = [add("rerank", dict(w=w, weights=m, strength=0.0, final=False))
            for m, w in itertools.product(mixes, (0.6, 0.7, 0.8, 0.9, 1.0))]
    b = pick(base)
    ladder.append(("+ reranker 8B", {"r": b["_r"], "cfg": b["cfg"]}))
    extra = add_refiners(a, mats, recs, "ucc")
    if extra:
        second = [add("refine", {**b["cfg"], "refine": {n: v for n, v in zip(extra, vs) if v}})
                  for vs in itertools.product((0.0, 0.1, 0.2, 0.35, 0.5), repeat=len(extra))]
        b = max(second, key=lambda r: r["A"]["mAP"])
        ladder.append(("+ second pass on top-10", {"r": b["_r"], "cfg": b["cfg"]}))
    hard = add("chsia", {**b["cfg"], "final": True})
    ladder.append(("+ CH-SIA rank 1 only (M4 rule)", {"r": hard["_r"], "cfg": hard["cfg"]}))
    grid = [add("price", {**b["cfg"], "strength": s, "temp": t, "none_margin": m, "final": f})
            for s, t, m, f in itertools.product((0.5, 1.0), (0.1, 0.15, 0.3, 0.5), (1.0, 1.5, 3.0), (False, True))]
    best = pick(grid)
    ladder.append(("+ price ranking (M5)", {"r": best["_r"], "cfg": best["cfg"]}))
    chosen = max((hard, best), key=lambda r: r["A"]["mAP"])
    ref = m4_ranks(a, len(recs))
    if ref is not None:
        ladder.insert(0, ("team M4 (M2 + 2B + CH-SIA)", {"r": ref}))
    lines = ["| stage | A mAP | B mAP | B R@1 | B R@5 | B R@10 | B delta vs previous [95% CI] |", "|---|---|---|---|---|---|---|"]
    prev = None
    for name, x in ladder:
        ma, mb = metrics_from_ranks(x["r"][A]), metrics_from_ranks(x["r"][B])
        ci = "" if prev is None else "{:+.2f} [{:+.2f}, {:+.2f}]".format(*paired_ci(prev[B], x["r"][B]))
        lines.append(f"| {name} | {ma['mAP']} | {mb['mAP']} | {mb['R@1']} | {mb['R@5']} | {mb['R@10']} | {ci} |")
        prev = x["r"]
    if ref is not None:
        for tag, h in (("half B", B), ("all", np.arange(len(recs)))):
            lines.append("\nchosen M5 vs team M4, {}: {:+.2f} mAP, 95% CI [{:+.2f}, {:+.2f}]".format(
                tag, *paired_ci(ref[h], chosen["_r"][h])))
    lines.append(f"\nchosen config (half A): `{json.dumps(chosen['cfg'])}`")
    (out / "ucc_report.md").write_text("\n".join(lines) + "\n")
    (out / "sweep_m5.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "_r"} for r in rows], indent=1))
    (out / "m5_config.json").write_text(json.dumps({"k": a.k, "cfg": chosen["cfg"]}, indent=1))
    print("\n".join(lines))


def export(a: argparse.Namespace) -> None:
    from src.eval.submission import export_submission, validate_submission

    out = Path(a.out_dir)
    conf = json.loads((out / "m5_config.json").read_text())
    recs = json.loads((out / "pool_pab2026.json").read_text())["records"]
    k, cfg = conf["k"], conf["cfg"]
    caches = {n: c for n, c in load_caches(a.cache).items() if cfg["weights"].get(n)}
    mats = score_matrices(recs, caches, k)
    if cfg.get("refine"):
        a.refine = [x for x in a.refine if x.partition("=")[0] in cfg["refine"]]
        assert len(a.refine) == len(cfg["refine"]), "pass --refine for every second-pass scorer in the config"
        add_refiners(a, mats, recs, "pab2026")
    ids = [[c["gallery_id"] for c in r["candidates"][:k]] for r in recs]
    order = rank_all(mats, ids, cfg)
    ranking = {r["query_id"]: [ids[i][j] for j in order[i][:10]] for i, r in enumerate(recs)}
    dst = out / f"sub_{a.name}"
    dst.mkdir(parents=True, exist_ok=True)
    _, zp = export_submission(ranking, a.query_index, dst, topk=10)
    rep = validate_submission(zp, a.query_index)
    rep.update(unique_top1=len({v[0] for v in ranking.values()}), config=conf, caches=a.cache)
    (dst / "predict_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("sweep", "export"))
    p.add_argument("--out-dir", default="runs/m5")
    p.add_argument("--cache", action="append", required=True, help="name=scores.jsonl")
    p.add_argument("--refine", action="append", default=[], help="name=second-pass scores.jsonl")
    p.add_argument("--m4-cache", default=None, help="team 2B K20 ucc cache (baseline row)")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--query-index", default="data/audit/query_index.txt")
    p.add_argument("--name", default="m5")
    a = p.parse_args()
    {"sweep": sweep, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
