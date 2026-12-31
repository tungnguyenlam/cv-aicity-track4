"""Enlarged-image second pass on the unsure queries, tested on ``dev`` (CPU).

    python scripts/m7_up.py select --dataset dev       # pool_dev@doubt.json: the 40 % least sure queries, top 10 each
    python scripts/m7_up.py eval   --score up           # needs up_dev.jsonl; weight on half A, report on half B

Unsure = small gap between the two best scores of the current method (no labels), as in scripts/second_look.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.m7 import PRICE, Data, ci, metrics, zrow  # noqa: E402
from src.rerank.m5 import _z, settle  # noqa: E402
from src.rerank.qwen_reranker import RerankScoreCache  # noqa: E402

GRID = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)


class Second:
    def __init__(self, a: argparse.Namespace) -> None:
        self.d = d = Data(Path(a.out_dir), a.dataset, [], {"rr8": "rr8"})
        s1 = d.first({"base": 1.0})
        self.top = np.argsort(-s1, axis=1, kind="stable")[:, : a.k]
        take = lambda x: np.take_along_axis(x, self.top, 1)  # noqa: E731
        self.s = 0.9 * zrow(take(d.m["rr8"])) + 0.1 * zrow(take(s1))
        self.ids = [[d.ids[i][j] for j in row] for i, row in enumerate(self.top)]
        self.base = self.order(self.s)

    def order(self, s: np.ndarray) -> np.ndarray:
        out = np.zeros(s.shape, int)
        for g in self.d.groups.values():
            out[g] = settle(s[g], [self.ids[i] for i in g], PRICE)
        return out

    def ranks(self, o: np.ndarray) -> np.ndarray:
        hit = np.take_along_axis(self.top, o, 1) == self.d.gt[:, None]
        return np.where(hit.any(1), hit.argmax(1) + 1, o.shape[1] + 1)

    def doubt(self, frac: float) -> np.ndarray:
        t = -np.sort(-self.s, axis=1)[:, :2]
        out = np.zeros(len(t), bool)
        for g in self.d.groups.values():
            out[g[np.argsort((t[:, 0] - t[:, 1])[g], kind="stable")[: round(frac * len(g))]]] = True
        return out


def select(a: argparse.Namespace) -> None:
    x = Second(a)
    m = x.doubt(a.frac)
    recs = [{**r, "candidates": [{"gallery_id": x.ids[i][j]} for j in x.base[i][: a.n_top]]} for i, r in enumerate(x.d.recs) if m[i]]
    Path(a.out_dir, f"pool_{a.dataset}@doubt.json").write_text(json.dumps({"meta": {"frac": a.frac}, "records": recs}))
    print(f"{a.dataset}: {len(recs)} queries, {sum(len(r['candidates']) for r in recs)} pairs")
    if a.dataset == "dev":
        r = x.ranks(x.base)
        for s, g in x.d.groups.items():
            print(f"  {s}: {100 * (m & (r > 1))[g].sum() / (r > 1)[g].sum():.0f}% of the rank-1 errors, GT in the 10: {100 * (r[g][m[g]] <= 10).mean():.1f}%")


def evaluate(a: argparse.Namespace) -> None:
    x, rng, A, B = Second(a), np.random.default_rng(0), {}, {}
    for s, g in x.d.groups.items():  # the split of m7_eval.py
        p = rng.permutation(g)
        A[s], B[s] = p[: len(p) // 2], p[len(p) // 2 :]
    ap = lambda r: np.where(r <= 10, 1 / r, 0)  # noqa: E731
    c = RerankScoreCache(Path(a.out_dir) / f"{a.score}_{a.dataset}.jsonl")._entries
    U = np.array([[c.get((r["query_id"], g), {}).get("logit", np.nan) for g in row] for r, row in zip(x.d.recs, x.ids)], float)
    print(f"{int(np.isfinite(U).any(1).sum())} queries with a second pass")
    b, R = x.ranks(x.base), {w: x.ranks(x.order(x.s + w * _z(U))) for w in GRID}
    for w, r in R.items():
        print(f"w {w}: A {100 * np.mean([ap(r)[i].mean() for i in A.values()]):.2f}")
    w = max(GRID, key=lambda v: np.mean([ap(R[v])[i].mean() for i in A.values()]))
    print(f"picked w = {w}")
    for s, g in x.d.groups.items():
        print(f"  {s:5s} B before {metrics(b[B[s]])}  after {metrics(R[w][B[s]])}  delta {ci(b[B[s]], R[w][B[s]])}  all {ci(b[g], R[w][g])}")
    e = np.concatenate(list(B.values()))
    print(f"  both  B delta {ci(b[e], R[w][e])}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("select", "eval"))
    p.add_argument("--dataset", default="dev")
    p.add_argument("--out-dir", default="runs/m7")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--frac", type=float, default=0.4)
    p.add_argument("--n-top", type=int, default=10)
    p.add_argument("--score", default="up")
    a = p.parse_args()
    {"select": select, "eval": evaluate}[a.cmd](a)
