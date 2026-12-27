"""Second look at the doubtful queries of M5: pick them, evaluate extra scorers on sibling-free ucc, export PAB2026.

    python scripts/second_look.py select                          # pool_{ucc,pab2026}@doubt.json (input of m5_gpu.py score)
    python scripts/second_look.py eval   --scores up=runs/m5/up768 --scores cap=runs/m5/cap768
    python scripts/second_look.py holdout                         # pool_ucc@h.json: 764 fresh videos (needs rr8_ucc@h.jsonl)
    python scripts/second_look.py verify --datasets ucc@h --scores ...  # frozen config on them (ucc@s: restyle_holdout.py)
    python scripts/second_look.py export --scores up=runs/m5/up768 --scores cap=runs/m5/cap768 --name m6
    # M5 + zoom: every query (--frac 1 --pool all), upscaled 8B and 2B views, M5's 2B pass kept (scripts/runpod_m5_zoom.sh)
    python scripts/second_look.py eval --pool all --rr2 keep --scores up8=runs/m5/zoom8_768u --scores up2=runs/m5/zoom2_768u --name m5zoom

``--scores name=prefix`` reads ``<prefix>_ucc.jsonl`` / ``<prefix>_pab2026.jsonl``.

Doubt = small gap between the two best M5 scores (no labels). It marks rank-1 errors with AUROC 0.94 on ucc, so a costly
scorer only needs to see ``--frac`` of the queries.

Sibling-free ucc ("ucc-1f"): PAB2026 has almost no near-duplicate frames while every ucc video gives 5 frames. For each
frame index f only the queries and images with that index are kept (300 queries, 1,064 images); metrics are averaged
over the 5 values of f. Weights are picked on every other video (half A) and reported on the rest (half B).

Holdout ``ucc@h``: the 764 ucc videos that no reranker decision has used, one frame each, against the 1,064 images with
the same frame index. Read once, after the config is frozen.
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

from src.rerank.m5 import fused_scores, partial_matrix, score_matrices, settle  # noqa: E402
from src.rerank.qwen_reranker import RerankScoreCache  # noqa: E402

GRID = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)


def frame(g: str) -> str:
    return g.rsplit("_", 1)[1].split(".")[0]


class Data:
    """M5 inputs of one dataset; for ucc also the sibling-free mask and one assignment group per frame index."""

    def __init__(self, a: argparse.Namespace, name: str) -> None:
        out, self.name = Path(a.out_dir), name
        conf = json.loads((out / "m5_config.json").read_text())
        self.cfg = conf["cfg"]
        self.recs = json.loads((out / f"pool_{name}.json").read_text())["records"]
        self.k = min(conf["k"], len(self.recs[0]["candidates"]))
        self.ids = [[c["gallery_id"] for c in r["candidates"][: self.k]] for r in self.recs]
        self.mats = score_matrices(self.recs, {"rr8": self.cache(out / f"rr8_{name}.jsonl")}, self.k)
        if (out / f"rr2_{name}.jsonl").is_file():
            self.add("rr2", self.cache(out / f"rr2_{name}.jsonl"), out / f"pool_{name}@top.json")
        else:
            self.cfg = {**self.cfg, "refine": {}}
        self.keep = np.ones((len(self.recs), self.k), dtype=bool)
        self.groups = [np.arange(len(self.recs))]
        if name == "ucc":
            f = np.array([frame(r["gt_gallery_id"]) for r in self.recs])
            self.keep = np.array([[frame(g) == x for g in row] for row, x in zip(self.ids, f)])
            self.groups = [np.flatnonzero(f == x) for x in np.unique(f)]
        if name.startswith("ucc"):
            self.video = np.unique([r["gt_gallery_id"].rsplit("_", 1)[0] for r in self.recs], return_inverse=True)[1]
            self.gt = np.array([row.index(r["gt_gallery_id"]) if r["gt_gallery_id"] in row else -1
                                for row, r in zip(self.ids, self.recs)])

    @staticmethod
    def cache(path: Path) -> dict:
        return RerankScoreCache(path)._entries

    def add(self, key: str, cache: dict, pool: Path) -> None:
        """Scores of a pass that only saw the pairs in ``pool``; a missing pair raises."""
        seen = {r["query_id"]: {c["gallery_id"] for c in r["candidates"]} for r in json.loads(pool.read_text())["records"]}
        self.mats[key] = partial_matrix(self.recs, cache, self.k, [seen.get(r["query_id"], set()) for r in self.recs])

    def run(self, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
        """``(fused scores, final order)``; each group is settled on its own."""
        s = fused_scores(self.mats, cfg, self.keep)
        order = np.zeros(s.shape, dtype=int)
        for g in self.groups:
            order[g] = settle(s[g], [self.ids[i] for i in g], cfg)
        return s, order

    def ranks(self, order: np.ndarray) -> np.ndarray:
        """GT rank; a GT outside the pool goes right behind the kept candidates."""
        return np.where(self.gt < 0, self.keep.sum(1) + 1, (order == self.gt[:, None]).argmax(1) + 1)


def second_cfg(cfg: dict, extra: dict[str, float], rr2: float) -> dict:
    return {**cfg, "refine": {**({"rr2": rr2} if rr2 else {}), **{k: v for k, v in extra.items() if v}}}


def select(a: argparse.Namespace) -> None:
    for name in a.datasets.split(","):
        d = Data(a, name)
        s, order = d.run(d.cfg)
        top2 = -np.sort(-s, axis=1)[:, :2]
        gap = top2[:, 0] - top2[:, 1]
        doubt = np.zeros(len(gap), dtype=bool)
        for g in d.groups:  # rank-based inside each assignment group, so the share is the same on every dataset
            doubt[g[np.argsort(gap[g], kind="stable")[: round(a.frac * len(g))]]] = True
        recs = [{**r, "candidates": [r["candidates"][j] for j in order[i] if d.keep[i, j]][: a.n_top]}
                for i, r in enumerate(d.recs) if doubt[i]]
        Path(a.out_dir, f"pool_{name}@{a.pool}.json").write_text(
            json.dumps({"meta": {"frac": a.frac, "n_top": a.n_top}, "records": recs}))
        msg = f"{name}: {len(recs)}/{len(d.recs)} queries, {sum(len(r['candidates']) for r in recs)} pairs"
        if name.startswith("ucc"):
            r = d.ranks(order)
            msg += f"; they hold {100 * (doubt & (r > 1)).sum() / (r > 1).sum():.0f}% of the rank-1 errors"
        print(msg)


def metrics(r: np.ndarray) -> str:
    return " | ".join(f"{100 * x:.2f}" for x in (np.mean(1 / r), *(np.mean(r <= k) for k in (1, 5, 10))))


def delta(d: Data, a: np.ndarray, b: np.ndarray, sel: np.ndarray, n: int = 4000) -> list[float]:
    """mAP(b) - mAP(a) with a 95% bootstrap CI that resamples videos (frames of one video are correlated)."""
    x = 100 * (1 / b - 1 / a)[sel]
    u, inv = np.unique(d.video[sel], return_inverse=True)
    tot, cnt = np.bincount(inv, x), np.bincount(inv)
    ix = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    m = tot[ix].sum(1) / cnt[ix].sum(1)
    return [float(x.mean()), *map(float, np.percentile(m, [2.5, 97.5]))]


def scorers(a: argparse.Namespace, d: Data) -> list[str]:
    names = []
    for spec in a.scores:
        n, _, prefix = spec.partition("=")
        d.add(n, d.cache(Path(f"{prefix}_{d.name}.jsonl")), Path(a.out_dir) / f"pool_{d.name}@{a.pool}.json")
        names.append(n)
    return names


def holdout(a: argparse.Namespace, k: int = 12, index: str = "3") -> None:
    """One frame of every video outside the first 300, candidates = top-k among the images with that frame index."""
    from scripts.m5_gpu import N_DEV, load_dataset, load_sims
    from src.retrieval.pool import build_pool, fuse_sims

    out = Path(a.out_dir)
    sims, qids, gids = load_sims(out, "ucc")
    w = json.loads((out / "pool_select.json").read_text())["w_qwen"]
    cols = np.flatnonzero([frame(str(g)) == index for g in gids])
    rows = cols[cols >= N_DEV]  # ucc query i describes image i
    fused = fuse_sims({n: s[rows] for n, s in sims.items()}, {"m2": 1 - w, "qwen": w})[:, cols]
    caps = load_dataset("ucc", Path(a.data))["caps"]
    recs = build_pool({"fused": fused}, {"fused": 1.0}, qids[rows], [caps[i] for i in rows], gids[cols], k,
                      np.searchsorted(cols, rows))
    (out / "pool_ucc@h.json").write_text(json.dumps({"meta": {"k": k, "frame": index}, "records": recs}))
    r = np.array([x["gt_rank"] for x in recs])
    print(f"holdout: {len(recs)} queries, {len(cols)} images; pool mAP {100 * np.mean(1 / r):.2f}, R@{k} {100 * np.mean(r <= k):.2f}")


def verify(a: argparse.Namespace) -> None:
    """Frozen config vs M5 on a holdout (both without the 2B pass, which was not run there)."""
    out = Path(a.out_dir)
    d = Data(a, a.datasets)
    cfg = json.loads((out / f"{a.name}_config.json").read_text())["cfg"]
    cfg = {**cfg, "refine": {k: v for k, v in cfg["refine"].items() if k != "rr2"}}
    scorers(a, d)
    r0, r1 = d.ranks(d.run(d.cfg)[1]), d.ranks(d.run(cfg)[1])
    x = delta(d, r0, r1, np.ones(len(r0), dtype=bool))
    text = (f"{a.datasets}: {len(r0)} fresh videos\n\n| config | mAP | R@1 | R@5 | R@10 |\n|---|---|---|---|---|\n| M5 without 2B | {metrics(r0)} |\n"
            f"| {json.dumps(cfg['refine'])} | {metrics(r1)} |\n\ndelta {x[0]:+.2f} mAP, 95% CI [{x[1]:+.2f}, {x[2]:+.2f}]; "
            f"queries better {int((r1 < r0).sum())}, worse {int((r1 > r0).sum())}")
    if "style" in d.recs[0]:
        st = np.array([r["style"] for r in d.recs])
        text += "\n\n| wording | queries | M5 mAP | new mAP |\n|---|---|---|---|"
        for s in np.unique(st):
            text += f"\n| {s} | {(st == s).sum()} | {100 * np.mean(1 / r0[st == s]):.2f} | {100 * np.mean(1 / r1[st == s]):.2f} |"
    (out / f"{a.name}_{a.datasets}.md").write_text(text + "\n")
    print(text)


def evaluate(a: argparse.Namespace) -> None:
    d = Data(a, "ucc")
    names = scorers(a, d)
    A, B, full = d.video % 2 == 0, d.video % 2 == 1, np.ones(len(d.recs), dtype=bool)
    r0 = d.ranks(d.run(d.cfg)[1])
    lines = [f"ucc-1f, {len(r0)} queries; second look at {int(np.isfinite(d.mats[names[0]]).any(1).sum())} doubtful ones", "",
             "| config | mAP | R@1 | R@5 | R@10 | delta all [95% CI] | delta A | delta B [95% CI] |", "|---|---|---|---|---|---|---|---|",
             f"| M5 (submitted) | {metrics(r0)} | | | |"]
    rows = []

    # "keep": the 2B pass keeps the weight M5 was submitted with, so only the new scorers change (one change per test)
    rr2s = (float(d.cfg.get("refine", {}).get("rr2", 0.0)),) if a.rr2 == "keep" else (0.0, 0.5)

    def add(label: str, sets: list[str]) -> None:
        best = None
        for rr2 in rr2s:
            for vs in itertools.product(GRID, repeat=len(sets)):
                cfg = second_cfg(d.cfg, dict(zip(sets, vs)), rr2)
                r = d.ranks(d.run(cfg)[1])
                m = np.mean(1 / r[A])
                if best is None or m > best[0] + 1e-9:
                    best = (m, cfg, r)
        _, cfg, r = best
        al, da, db = delta(d, r0, r, full), delta(d, r0, r, A), delta(d, r0, r, B)
        rows.append({"label": label, "cfg": cfg, "all": al, "A": da, "B": db})
        lines.append(f"| {label} `{json.dumps(cfg['refine'])}` | {metrics(r)} | {al[0]:+.2f} [{al[1]:+.2f}, {al[2]:+.2f}] | "
                     f"{da[0]:+.2f} | {db[0]:+.2f} [{db[1]:+.2f}, {db[2]:+.2f}] |")

    for n in names:
        add(n, [n])
    if len(names) > 1:
        add("+".join(names), names)
    pick = max(rows, key=lambda x: x["A"][0])
    # share of rank-1 changes vs M5: compare with the PAB2026 share printed by export before submitting
    r1 = d.ranks(d.run(pick["cfg"])[1])
    o0, o1 = d.run(d.cfg)[1][:, 0], d.run(pick["cfg"])[1][:, 0]
    lines += ["", f"picked on half A: {pick['label']} `{json.dumps(pick['cfg'])}`",
              f"rank-1 changed vs M5 on {100 * np.mean(o0 != o1):.1f}% of ucc-1f queries "
              f"(better {int((r1 < r0).sum())}, worse {int((r1 > r0).sum())})"]
    out = Path(a.out_dir)
    (out / f"{a.name}_report.md").write_text("\n".join(lines) + "\n")
    (out / f"{a.name}_config.json").write_text(json.dumps({"k": d.k, "cfg": pick["cfg"], "rows": rows}, indent=1))
    print("\n".join(lines))


def keep_first(first: np.ndarray, order: np.ndarray) -> np.ndarray:
    """``order`` with the rank-1 candidate of ``first`` moved to the front; the rest keeps its relative order."""
    return np.array([np.r_[f[0], o[o != f[0]]] for f, o in zip(first, order)])


def export(a: argparse.Namespace) -> None:
    from src.eval.submission import export_submission, validate_submission

    out = Path(a.out_dir)
    d = Data(a, "pab2026")
    cfg = json.loads((out / f"{a.name}_config.json").read_text())["cfg"]
    a.scores = [x for x in a.scores if x.partition("=")[0] in cfg["refine"]]
    names = scorers(a, d)
    missing = set(cfg["refine"]) - {"rr2", *names}
    if missing:
        raise SystemExit(f"pass --scores for {sorted(missing)}")
    base, order = d.run(d.cfg)[1], d.run(cfg)[1]
    if a.keep_m5_first:
        order = keep_first(base, order)
    ranking = {r["query_id"]: [d.ids[i][j] for j in order[i][:10]] for i, r in enumerate(d.recs)}
    dst = out / f"sub_{a.name}{'_m5first' if a.keep_m5_first else ''}"
    dst.mkdir(parents=True, exist_ok=True)
    _, zp = export_submission(ranking, a.query_index, dst, topk=10)
    rep = validate_submission(zp, a.query_index)
    rep.update(unique_top1=len({v[0] for v in ranking.values()}), top1_changed_vs_m5=int((base[:, 0] != order[:, 0]).sum()),
               top1_changed_vs_m5_pct=round(100 * float(np.mean(base[:, 0] != order[:, 0])), 1),
               config=cfg, scores=a.scores, keep_m5_first=a.keep_m5_first)
    (dst / "predict_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("select", "eval", "holdout", "verify", "export"))
    p.add_argument("--data", default="data")
    p.add_argument("--out-dir", default="runs/m5")
    p.add_argument("--datasets", default="ucc,pab2026")
    p.add_argument("--frac", type=float, default=0.4, help="select: share of the least sure queries (1.0 = all)")
    p.add_argument("--pool", default="doubt", help="pool tag: select writes / scorers read pool_<dataset>@<pool>.json")
    p.add_argument("--rr2", choices=("grid", "keep"), default="grid",
                   help="eval: try the 2B pass at 0 and 0.5 (grid) or keep M5's own weight (keep)")
    p.add_argument("--n-top", type=int, default=10)
    p.add_argument("--scores", action="append", default=[], help="name=prefix of the score files")
    p.add_argument("--query-index", default="data/audit/query_index.txt")
    p.add_argument("--name", default="m6")
    p.add_argument("--keep-m5-first", action="store_true", help="export: rank 1 from M5, ranks 2-10 from the config")
    a = p.parse_args()
    {"select": select, "eval": evaluate, "holdout": holdout, "verify": verify, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
