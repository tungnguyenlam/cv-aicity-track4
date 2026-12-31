"""Evaluate score variants on ``twin`` (scripts/build_twin_dev.py): one same-video rival per query, like the test set.

    python scripts/twin_eval.py --out-dir runs/twin

Files in --out-dir (each optional except the first two): pool_twin.json, rr8_twin.jsonl, rr2_twin.jsonl (2B, top 10),
up8_twin.jsonl / up2_twin.jsonl (enlarged images, top 10), cap_twin.jsonl (reverse captioning, top 10),
pair_twin.jsonl (side by side). Weights are picked on half A of the videos, reported on half B; 95% CIs resample videos.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rerank.m5 import fused_scores, settle  # noqa: E402
from src.rerank.qwen_reranker import RerankScoreCache  # noqa: E402

M5 = {"w": 0.9, "weights": {"rr8": 1.0}, "refine": {"rr2": 0.5}, "strength": 1.0, "temp": 0.15, "none_margin": 1.5, "final": True}
SECOND = ("rr2", "up8", "up2", "cap")
KAPPA = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


class Scores:
    def __init__(self, out: Path, name: str, zoom: dict | bool = False) -> None:
        self.recs = json.loads((out / f"pool_{name}.json").read_text())["records"]
        self.ids = [[c["gallery_id"] for c in r["candidates"]] for r in self.recs]
        self.m = {"pool": np.array([[c["s1_score"] for c in r["candidates"]] for r in self.recs])}
        for key in ("rr8", *SECOND):
            p = out / f"{key}_{name}.jsonl"
            if p.is_file():
                c = RerankScoreCache(p)._entries
                self.m[key] = np.array([[c.get((r["query_id"], g), {}).get("logit", np.nan) for g in x]
                                        for r, x in zip(self.recs, self.ids)], float)
        if np.isnan(self.m["rr8"]).any():
            raise ValueError(f"{int(np.isnan(self.m['rr8']).sum())} pairs without an 8B score")
        self.zoom = json.loads((out / "zoom_config.json").read_text()) if zoom is True else zoom or {}
        self.u, self.pair = np.zeros(len(self.recs)), np.full((len(self.recs), 2), -1)
        p = out / f"pair_{name}.jsonl"
        if p.is_file():
            c = {o["query_id"]: o for o in map(json.loads, p.read_text().splitlines())}
            for i, r in enumerate(self.recs):
                if r["query_id"] in c:
                    self.u[i], self.pair[i] = c[r["query_id"]]["u"], [self.ids[i].index(g) for g in c[r["query_id"]]["pair"]]

    def cfg(self, refine: dict | None = None) -> dict:
        r = {**M5["refine"], **self.zoom} if refine is None else refine
        return {**M5, "refine": {k: v for k, v in r.items() if v and k in self.m}}

    def fused(self, refine: dict | None = None, kappa: float = 0.0, frac: float = 1.0) -> np.ndarray:
        s = fused_scores(self.m, self.cfg(refine))
        if kappa:
            i = np.flatnonzero(self.pair[:, 0] >= 0)
            a, b = self.pair[i].T
            if frac < 1:  # least sure queries only
                keep = np.argsort(np.abs(s[i, a] - s[i, b]), kind="stable")[: round(frac * len(i))]
                i, a, b = i[keep], a[keep], b[keep]
            s[i, a] += kappa / 2 * self.u[i]
            s[i, b] -= kappa / 2 * self.u[i]
        return s

    def order(self, s: np.ndarray, match: bool = True) -> np.ndarray:
        return settle(s, self.ids, M5 if match else {})


def table(d: Scores, name: str, data: Path) -> None:
    q = json.loads((data / name / f"{name}.json").read_text())["queries"]
    q = {x["qid"]: x for x in q}
    q = [q[r["query_id"]] for r in d.recs]
    gt = np.array([x.index(y["gt"]) if y["gt"] in x else -1 for x, y in zip(d.ids, q)])
    rival = np.array([x.index(y["rival"]) if y["rival"] in x else -2 for x, y in zip(d.ids, q)])
    video = np.unique([y["video"] for y in q], return_inverse=True)[1]
    distinct = np.array([y["thumb_sim"] <= 0.95 for y in q])
    A, B = video % 2 == 0, video % 2 == 1

    def ranks(s: np.ndarray, match: bool = True) -> tuple[np.ndarray, np.ndarray]:
        o = d.order(s, match)
        r = np.where(gt < 0, o.shape[1] + 1, (o == gt[:, None]).argmax(1) + 1)
        return r, o[:, 0]

    ap = lambda r: np.where(r <= 10, 100 / r, 0)  # noqa: E731

    def ci(r0: np.ndarray, r1: np.ndarray, sel: np.ndarray) -> str:
        x = (ap(r1) - ap(r0))[sel]
        u, inv = np.unique(video[sel], return_inverse=True)
        ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u)))
        m = np.bincount(inv, x)[ix].sum(1) / np.bincount(inv)[ix].sum(1)
        return f"{x.mean():+.2f} [{np.percentile(m, 2.5):+.2f}, {np.percentile(m, 97.5):+.2f}]"

    def show(label: str, s: np.ndarray, base: np.ndarray | None = None, match: bool = True) -> np.ndarray:
        r, first = ranks(s, match)
        extra = "" if base is None else f"  B {ci(base, r, B)}  all {ci(base, r, A | B)}  distinct pairs {ci(base, r, distinct)}"
        print(f"{label:38s} mAP {ap(r).mean():.2f}  R@1 {100 * (r == 1).mean():.2f}  R@10 {100 * (r <= 10).mean():.2f}  "
              f"rank 1 = rival {100 * (first == rival).mean():.2f}%{extra}")
        return r

    def pick(names: list[str], grid: tuple, fixed: dict) -> dict:
        best = max(itertools.product(grid, repeat=len(names)),
                   key=lambda v: ap(ranks(d.fused({**fixed, **dict(zip(names, v))}))[0])[A].mean())
        return {**fixed, **dict(zip(names, best))}

    print(f"{len(q)} queries, gt in pool {100 * (gt >= 0).mean():.2f}%, distinct pairs {100 * distinct.mean():.0f}%")
    no2 = d.fused({})
    show("first stage", d.m["pool"], match=False)
    show("8B, no matching", no2, match=False)
    show("8B", no2)
    m5 = show("M5 (8B + 2B, matching)", d.fused({"rr2": 0.5}))
    grid = (0.0, 0.25, 0.5, 1.0)
    base_cfg, base = {"rr2": 0.5}, m5
    for names in (["up8"], ["up2"], ["up8", "up2"], ["cap"], ["up8", "cap"]):
        if all(n in d.m for n in names):
            c = pick(names, grid, {"rr2": 0.5})
            r = show("M5 + " + " + ".join(f"{c[n]} {n}" for n in names), d.fused(c), m5)
            if names == ["up8", "up2"]:
                base_cfg, base = c, r
    if "up8" in d.m and "cap" in d.m:  # M6 as submitted (below M5 on the server): up + cap on the 40% least sure queries, no 2B
        t = -np.sort(-d.fused({"rr2": 0.5}), axis=1)
        unsure = np.zeros(len(t), bool)
        unsure[np.argsort(t[:, 0] - t[:, 1], kind="stable")[: round(0.4 * len(t))]] = True
        full = {n: d.m[n] for n in ("up8", "cap")}
        d.m.update({n: np.where(unsure[:, None], v, np.nan) for n, v in full.items()})
        c = pick(["up8", "cap"], grid[1:], {})
        show(f"M6 rebuilt (up {c['up8']}, cap {c['cap']})", d.fused(c), m5)
        d.m.update(full)
    if (d.pair[:, 0] >= 0).any():
        i = d.pair[:, 0] >= 0
        right = np.where(d.pair[:, 0] == gt, 1, np.where(d.pair[:, 1] == gt, -1, 0))
        k = i & (right != 0)
        print(f"side by side alone: right on {100 * (np.sign(d.u) == right)[k].mean():.1f}% of {k.sum()} pairs that hold the answer; "
              f"rank order alone {100 * (right == 1)[k].mean():.1f}%")
        for label, c, b in (("M5", {"rr2": 0.5}, m5), ("M5 + enlarged", base_cfg, base)):
            for frac in (0.3, 1.0):
                kap = max(KAPPA, key=lambda x: ap(ranks(d.fused(c, x, frac))[0])[A].mean())
                show(f"{label} + side by side {frac:.0%} k={kap}", d.fused(c, kap, frac), b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="runs/twin")
    p.add_argument("--dataset", default="twin")
    p.add_argument("--data", default="data")
    a = p.parse_args()
    table(Scores(Path(a.out_dir), a.dataset), a.dataset, Path(a.data))
