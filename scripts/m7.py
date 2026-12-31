"""M7: more first-stage models and score variants on top of M5, chosen on the real ``dev`` set (build_real_dev.py).

    pool    CPU: top-200 of M2 + Qwen-embedding, the input of extra retrievers (stage1_colqwen.py score)
    pairs   CPU: pool_<ds>.json = union of the top-k of the base pool and of every extra first-stage fusion
    (evaluation and export: scripts/m7_eval.py)

PAB2026 is only ever read by ``pool`` / ``pairs`` / ``export`` with settings frozen on dev (challenge rule).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.rerank.m5 import settle  # noqa: E402
from src.rerank.qwen_reranker import RerankScoreCache  # noqa: E402

W_QWEN = 0.4  # M5 first stage: 0.6 M2 + 0.4 Qwen3-VL-Embedding-8B
PRICE = dict(strength=1.0, temp=0.15, none_margin=1.5, final=True)


def zrow(x: np.ndarray) -> np.ndarray:
    """Row z-score over finite entries, NaN -> row minimum (an unscored pair never gains)."""
    mu, sd = np.nanmean(x, 1, keepdims=True), np.nanstd(x, 1, keepdims=True)
    z = (x - mu) / (sd + 1e-6)
    return np.where(np.isfinite(z), z, np.nanmin(z, 1, keepdims=True))


def pool(a: argparse.Namespace) -> None:
    from scripts.embed_qwen3vl import load_dataset
    from scripts.m5_gpu import load_sims
    from src.retrieval.pool import build_pool

    out = Path(a.out_dir)
    for name in a.datasets.split(","):
        sims, qids, gids = load_sims(out, name)
        ds = load_dataset(name, Path(a.data))
        gt = None
        if "gt" in ds:
            pos = {g: j for j, g in enumerate(gids)}
            gt = np.array([pos[g] for g in ds["gt"]])
        recs = build_pool(sims, {"m2": 1 - W_QWEN, "qwen": W_QWEN}, qids, ds["caps"], gids, a.n_pool, gt)
        (out / f"pool200_{name}.json").write_text(json.dumps({"meta": {"w_qwen": W_QWEN}, "records": recs}))
        print(name, len(recs), "queries", "" if gt is None else metrics(np.array([r["gt_rank"] for r in recs])))


class Data:
    def __init__(self, out: Path, name: str, extra: list[str], caches: dict[str, str], base: str | None = None) -> None:
        self.recs = json.loads((out / f"pool200_{name}.json").read_text())["records"]
        self.ids = [[c["gallery_id"] for c in r["candidates"]] for r in self.recs]
        self.gt = np.array([x.index(r["gt_gallery_id"]) if r.get("gt_gallery_id") in x else -1
                            for x, r in zip(self.ids, self.recs)])
        self.m = {"m2": self.col("s_m2"), "qwen": self.col("s_qwen"), "base": self.col("s1_score")}
        for e in extra:
            s = json.loads((out / f"{e}_{name}.json").read_text())["scores"]
            self.m[e] = np.array([s[r["query_id"]] for r in self.recs])
        for n, p in caches.items():
            c = RerankScoreCache(out / f"{p}_{name}.jsonl")._entries
            self.m[n] = np.array([[c.get((r["query_id"], g), {}).get("logit", np.nan) for g in x]
                                  for r, x in zip(self.recs, self.ids)], dtype=float)
        src = np.array(["ucc" if r["query_id"].startswith("ucc") else "coco" for r in self.recs])
        self.groups = {s: np.flatnonzero(src == s) for s in np.unique(src)} if name == "dev" else {"all": np.arange(len(src))}

    def col(self, key: str) -> np.ndarray:
        return np.array([[c[key] for c in r["candidates"]] for r in self.recs])

    def first(self, w: dict[str, float]) -> np.ndarray:
        return sum(v * zrow(self.m[n]) for n, v in w.items() if v)

    def order(self, cfg: dict, k: int) -> tuple[np.ndarray, np.ndarray]:
        """``(positions, final order)``: top-k by the first stage, fused with the rerankers, then matched per group."""
        s1 = self.first(cfg["s1"])
        top = np.argsort(-s1, axis=1, kind="stable")[:, :k]
        take = lambda x: np.take_along_axis(x, top, 1)  # noqa: E731
        rr = sum(v * zrow(take(self.m[n])) for n, v in cfg["rr"].items() if v) if cfg["rr"] else 0
        s = cfg["w"] * (zrow(rr) if cfg["rr"] else 0) + (1 - cfg["w"]) * zrow(take(s1))
        out = np.zeros(top.shape, int)
        for g in self.groups.values():
            out[g] = settle(s[g], [[self.ids[i][j] for j in top[i]] for i in g], PRICE if cfg.get("match", True) else {})
        return top, out

    def ranks(self, cfg: dict, k: int) -> np.ndarray:
        top, o = self.order(cfg, k)
        hit = np.take_along_axis(top, o, 1) == self.gt[:, None]
        return np.where(hit.any(1), hit.argmax(1) + 1, k + 1)


def metrics(r: np.ndarray) -> str:
    ap = np.where(r <= 10, 1 / r, 0)
    return " | ".join(f"{100 * x:.2f}" for x in (ap.mean(), *(np.mean(r <= k) for k in (1, 5, 10))))


def ci(a: np.ndarray, b: np.ndarray) -> str:
    f = lambda r: np.where(r <= 10, 1 / r, 0)  # noqa: E731
    d = 100 * (f(b) - f(a))
    m = d[np.random.default_rng(0).integers(0, len(d), (4000, len(d)))].mean(1)
    return f"{d.mean():+.2f} [{np.percentile(m, 2.5):+.2f}, {np.percentile(m, 97.5):+.2f}]"


def pairs(a: argparse.Namespace) -> None:
    out = Path(a.out_dir)
    for name in a.datasets.split(","):
        d = Data(out, name, a.extra, {})
        fus = [{"base": 1.0}] + [{"m2": .3, "qwen": .2, **{e: .5 / len(a.extra) for e in a.extra}}] * bool(a.extra)
        tops = [np.argsort(-d.first(f), 1, kind="stable")[:, : a.k] for f in fus]
        n, recs = 0, []
        for i, r in enumerate(d.recs):
            keep = list(dict.fromkeys(int(x) for t in tops for x in t[i]))
            n += len(keep)
            recs.append({**r, "candidates": [r["candidates"][j] for j in keep]})
        (out / f"pool_{name}.json").write_text(json.dumps({"meta": {"k": a.k, "extra": a.extra}, "records": recs}))
        print(f"{name}: {len(recs)} queries, {n} pairs, max {max(len(r['candidates']) for r in recs)} per query")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("pool", "pairs"))
    p.add_argument("--data", default="data")
    p.add_argument("--out-dir", default="runs/m7")
    p.add_argument("--datasets", default="dev")
    p.add_argument("--extra", nargs="*", default=[], help="extra retrievers: <name>_<dataset>.json score files")
    p.add_argument("--n-pool", type=int, default=200)
    p.add_argument("--k", type=int, default=50)
    a = p.parse_args()
    {"pool": pool, "pairs": pairs}[a.cmd](a)


if __name__ == "__main__":
    main()
