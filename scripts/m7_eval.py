"""Compare M7 configs on ``dev`` (CPU) and export the frozen one to PAB2026.

    python scripts/m7_eval.py sweep  --extra ops --cache rr8 --cache rr8s
    python scripts/m7_eval.py export --extra ops --cache rr8 --cache rr8s --name m7

Selection: mean of the ucc and COCO mAP@10 on half A. Half B is only reported. PAB2026 never influences a choice.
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

from scripts.m7 import Data, ci, metrics  # noqa: E402

M5 = dict(s1={"base": 1.0}, rr={"rr8": 1.0}, w=0.9)


def simplex(names: list[str], step: float = 0.25) -> list[dict[str, float]]:
    n = round(1 / step)
    return [dict(zip(names, (i * step for i in t))) for t in itertools.product(range(n + 1), repeat=len(names)) if sum(t) == n]


def sweep(a: argparse.Namespace) -> None:
    d = Data(Path(a.out_dir), "dev", a.extra, {c: c for c in a.cache})
    rng, A, B = np.random.default_rng(0), {}, {}
    for s, g in d.groups.items():
        p = rng.permutation(g)
        A[s], B[s] = p[: len(p) // 2], p[len(p) // 2 :]
    ap = lambda r: np.where(r <= 10, 1 / r, 0)  # noqa: E731
    score = lambda r: float(np.mean([ap(r)[i].mean() for i in A.values()]))  # noqa: E731
    memo: dict[str, np.ndarray] = {}

    def ranks(c: dict) -> np.ndarray:
        key = json.dumps(c, sort_keys=True)
        if key not in memo:
            memo[key] = d.ranks(c, a.k)
        return memo[key]

    s1_all = [{"base": 1.0}] + [{"base": 1 - x, e: x} for e in a.extra for x in (0.25, 0.5, 0.75, 1.0)]
    if len(a.extra) > 1:
        s1_all += [m for m in simplex(["base", *a.extra]) if sum(v > 0 for v in m.values()) > 2]
    rr_all = simplex(list(a.cache))
    ws = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    one = [{"rr8": 1.0}]
    ladder = {
        "first stage only": [dict(s1={"base": 1.0}, rr={}, w=0.0, match=False)],
        "M5 (no 2B)": [M5],
        "+ new weight w": [dict(s1={"base": 1.0}, rr=r, w=w) for r in one for w in ws],
        **{f"+ {e} in first stage": [dict(s1=s, rr=one[0], w=w) for s in s1_all if set(s) <= {"base", e} for w in ws] for e in a.extra},
        **{f"rr8 + {c}": [dict(s1={"base": 1.0}, rr=r, w=w) for r in rr_all if {k for k, v in r.items() if v} <= {"rr8", c} for w in ws]
           for c in a.cache if c != "rr8"},
        "everything": [dict(s1=s, rr=r, w=w) for s in s1_all for r in rr_all for w in ws],
    }
    base = ranks(M5)
    best = None
    for name, cfgs in ladder.items():
        c = max(cfgs, key=lambda x: score(ranks(x)))
        r = ranks(c)
        best = c
        print(f"\n{name}  A {100 * score(r):.2f}  {json.dumps(c)}")
        for s in d.groups:
            print(f"   {s:5s} B mAP|R1|R5|R10 {metrics(r[B[s]])}   vs M5 {ci(base[B[s]], r[B[s]])}   all {ci(base[d.groups[s]], r[d.groups[s]])}")
    (Path(a.out_dir) / "m7_config.json").write_text(json.dumps({"k": a.k, "cfg": best}, indent=1))


def export(a: argparse.Namespace) -> None:
    from src.eval.submission import export_submission, validate_submission

    out = Path(a.out_dir)
    conf = json.loads(Path(a.config or out / "m7_config.json").read_text())
    d = Data(out, "pab2026", a.extra, {c: c for c in a.cache})
    top, o = d.order(conf["cfg"], conf["k"])
    pos = np.take_along_axis(top, o, 1)[:, :10]
    ranking = {r["query_id"]: [d.ids[i][j] for j in pos[i]] for i, r in enumerate(d.recs)}
    dst = out / f"sub_{a.name}"
    dst.mkdir(parents=True, exist_ok=True)
    _, zp = export_submission(ranking, a.query_index, dst, topk=10)
    rep = {**validate_submission(zp, a.query_index), "config": conf}
    (dst / "predict_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("sweep", "export"))
    p.add_argument("--out-dir", default="runs/m7")
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--cache", action="append", default=[])
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--config", default=None)
    p.add_argument("--name", default="m7")
    p.add_argument("--query-index", default="data/audit/query_index.txt")
    a = p.parse_args()
    {"sweep": sweep, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
