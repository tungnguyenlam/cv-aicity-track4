"""Measurements quoted in thinking/design_notes_vi.md. CPU only, reads the saved M5 / M6 scores in runs/m5.

    python thinking/evidence.py recall              # ucc: do the two shortlist models miss the same images?
    python thinking/evidence.py rivals far          # ucc with 0 / 1 / 4 same-video rivals (far | random | near rival)
    python thinking/evidence.py pairs|sizes|m6      # PAB2026, no labels: DIAGNOSIS ONLY

The track rules forbid using test outputs to select models or tune anything. pairs / sizes / m6 explain finished runs;
never pick a setting from them.
"""

import collections
import io
import itertools
import json
import sys
import zipfile
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rerank.m5 import fused_scores, partial_matrix, score_matrices, settle  # noqa: E402
from src.rerank.qwen_reranker import RerankScoreCache  # noqa: E402

M5 = ROOT / "runs/m5"
CFG = json.loads((M5 / "m5_config.json").read_text())["cfg"]


def cache(name):
    return RerankScoreCache(M5 / name)._entries


def records(name):
    return json.loads((M5 / name).read_text())["records"]


class Images:
    """Size and a 16 x 16 thumbnail vector (zero mean, unit length) per image."""

    def __init__(self, ucc):
        self.memo = {}
        if ucc:
            self.open = lambda g: Image.open(ROOT / "data/PAB2025" / g)
        else:
            z = zipfile.ZipFile(ROOT / "data/audit/gallery.zip")
            self.names = {n.split("/")[-1][:-4]: n for n in z.namelist() if n.endswith(".jpg")}
            self.open = lambda g: Image.open(io.BytesIO(z.read(self.names[g])))

    def size(self, g):
        return self.open(g).size

    def thumb(self, g):
        if g not in self.memo:
            a = np.asarray(self.open(g).convert("RGB").resize((16, 16)), float).ravel()
            a -= a.mean()
            self.memo[g] = a / (np.linalg.norm(a) + 1e-6)
        return self.memo[g]


def m5_on_pab():
    recs = records("pool_pab2026.json")
    seen = {r["query_id"]: {c["gallery_id"] for c in r["candidates"]} for r in records("pool_pab2026@top.json")}
    mats = score_matrices(recs, {"rr8": cache("rr8_pab2026.jsonl")}, 50)
    mats["rr2"] = partial_matrix(recs, cache("rr2_pab2026.jsonl"), 50, [seen[r["query_id"]] for r in recs])
    ids = [[c["gallery_id"] for c in r["candidates"][:50]] for r in recs]
    s = fused_scores(mats, CFG)
    order = settle(s, ids, CFG)
    before = [ids[i][j] for i, j in enumerate(s.argmax(1))]
    return ids, before, [[ids[i][j] for j in row[:10]] for i, row in enumerate(order)]


def mutual(final):
    own = {f[0]: i for i, f in enumerate(final)}
    return [i for i, f in enumerate(final) if own.get(f[1], i) != i and final[own[f[1]]][1] == f[0]], own


def pairs():
    _, before, final = m5_on_pab()
    n, im = len(final), Images(False)
    c = collections.Counter(before)
    print(f"before assignment: {len(c)} different rank-1 images, {sum(v for v in c.values() if v > 1)} queries share one; "
          f"assignment changes {sum(a != f[0] for a, f in zip(before, final))} rank-1 images")
    mut, own = mutual(final)
    print(f"rank-2 image is the rank-1 image of another query: {100 * np.mean([own.get(f[1], i) != i for i, f in enumerate(final)]):.1f}% "
          f"(chance {100 * (n - 1) / 36773:.1f}%); mutual pairs: {len(mut) // 2}")
    perm = np.random.default_rng(0).permutation(n)
    for name, a in (("mutual pairs", [(final[i][0], final[i][1]) for i in mut]),
                    ("random images", [(final[i][0], final[perm[i]][0]) for i in range(n)])):
        print(f"{name}: thumbnail cosine median {np.median([im.thumb(x) @ im.thumb(y) for x, y in a]):.3f}, "
              f"same frame size {100 * np.mean([im.size(x) == im.size(y) for x, y in a]):.0f}%")


def tokens(size, side):
    c = min(1.0, side / max(size))
    r = lambda v: max(64, int(round(v * c / 32)) * 32)
    return r(size[0]) * r(size[1]) // 1024


def sizes():
    ids, _, final = m5_on_pab()
    im = Images(False)
    everything = sorted(im.names)
    sample = [everything[i] for i in np.random.default_rng(0).choice(len(everything), 6000, replace=False)]
    for name, gs in (("gallery sample", sample), ("M5 rank 1", [f[0] for f in final]), ("M5 rank 2", [f[1] for f in final]),
                     ("M5 ranks 3-10", [g for f in final for g in f[2:]][::3])):
        s = [im.size(g) for g in gs]
        side = np.array([max(x) for x in s])
        print(f"{name:15s} long side median {np.median(side):.0f} px, >768 px {100 * np.mean(side > 768):.0f}%, <384 px {100 * np.mean(side < 384):.0f}%; "
              f"visual tokens median at 768: {np.median([tokens(x, 768) for x in s]):.0f}, at 1280: {np.median([tokens(x, 1280) for x in s]):.0f}")
    t50 = 50 * np.mean([tokens(im.size(g), 768) for row in ids[::4] for g in row[::3]])
    t10 = 10 * np.mean([tokens(im.size(g), 1280) for f in final[::2] for g in f])
    print(f"visual tokens per query: M5 first pass (50 images, 768) {t50:.0f}, top-10 at 1280 {t10:.0f} ({100 * t10 / t50:.0f}%)")
    plain, up = cache("rr8_pab2026.jsonl"), cache("up768u_pab2026.jsonl")
    d = [(max(im.size(k[1])) >= 768, abs(v["logit"] - plain[k]["logit"])) for k, v in up.items() if k in plain]
    print("enlarging changes the 8B logit by (median): images >= 768 px %.3f, smaller %.3f" %
          tuple(np.median([x for b, x in d if b == w]) for w in (True, False)))


def m6():
    for name, ucc in (("pab2026", False), ("ucc@s", True)):
        r8, up, cap = cache(f"rr8_{name}.jsonl"), cache(f"up768u_{name}.jsonl"), cache(f"cap768u_{name}.jsonl")
        im, rows = Images(ucc), []
        for r in records(f"pool_{name}@doubt.json"):
            q, (a, b) = r["query_id"], [c["gallery_id"] for c in r["candidates"][:2]]
            if (q, a) in r8 and (q, b) in r8:
                better = lambda c: c[(q, a)]["logit"] > c[(q, b)]["logit"]
                rows.append((im.thumb(a) @ im.thumb(b) > 0.5 and im.size(a) == im.size(b), better(r8) != better(up), better(r8) != better(cap)))
        x = np.array(rows)
        for label, m in (("same scene", x[:, 0]), ("different scene", ~x[:, 0])):
            print(f"{name:8s} top-2 {label:15s} n={m.sum():4d}: enlarged disagrees with 8B {100 * x[m, 1].mean():.1f}%, caption {100 * x[m, 2].mean():.1f}%")


def recall():
    e, m2 = np.load(M5 / "emb_ucc.npz", allow_pickle=True), np.load(M5 / "m2_ucc.npy").astype(np.float32)
    qwen = e["q"].astype(np.float32) @ e["g"].astype(np.float32).T
    z = lambda s: (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True)
    miss = lambda s: (s > s.diagonal()[:, None]).sum(1) >= 50
    a, b = miss(m2), miss(qwen)
    print("correct image outside the top 50 (%d queries): M2 %.2f%%, Qwen %.2f%%, both %.2f%% (independent errors: %.2f%%), 0.6/0.4 mix %.2f%%" %
          (len(a), *(100 * v for v in (a.mean(), b.mean(), (a & b).mean(), a.mean() * b.mean(), miss(0.6 * z(m2) + 0.4 * z(qwen)).mean()))))


def rivals(which="far"):
    recs, k = records("pool_ucc.json"), 50
    r8, r2 = cache("rr8_ucc.jsonl"), cache("rr2_ucc.jsonl")
    ids = [[c["gallery_id"] for c in r["candidates"][:k]] for r in recs]
    gt = [r["gt_gallery_id"] for r in recs]
    video = lambda g: g.rsplit("_", 1)[0]
    images, im, by_video = sorted({g for row in ids for g in row} | set(gt)), Images(True), collections.defaultdict(list)
    for g in images:
        by_video[video(g)].append(g)
    rng, rival = np.random.default_rng(0), [{}, {}]  # two disjoint pairs of frames per video
    for frames in by_video.values():
        left = list(frames)
        for t in range(2):
            if len(left) < 2:
                rival[t].update({g: None for g in left})
                left = []
                continue
            p, sim = list(itertools.combinations(left, 2)), lambda x: im.thumb(x[0]) @ im.thumb(x[1])
            a, b = min(p, key=sim) if which == "far" else max(p, key=sim) if which == "near" else p[rng.integers(len(p))]
            rival[t].update({a: b, b: a})
            left = [x for x in left if x not in (a, b)]
    col = lambda key: np.array([[c[key] for c in r["candidates"][:k]] for r in recs])
    logit = lambda c: np.array([[c[(r["query_id"], g)]["logit"] if (r["query_id"], g) in c else np.nan for g in row] for r, row in zip(recs, ids)])
    base, second = {"pool": col("s1_score"), "m2": col("s_m2"), "rr8": logit(r8)}, logit(r2)
    number = lambda g: g.rsplit("_", 1)[1]
    galleries = {0: [{g for g in images if number(g) == f} for f in sorted({number(g) for g in images})], 1: rival, 4: [set(images)]}

    def run(n_rivals, cfg, first="pool"):
        out = []
        for ok in galleries[n_rivals]:
            q = [i for i in range(len(recs)) if gt[i] in ok]
            keep = np.array([[g in ok for g in ids[i]] for i in q])
            m = {**{a: b[q] for a, b in base.items()}, "pool": base[first][q]}
            c = {a: b for a, b in cfg.items() if a != "refine"}
            if cfg.get("refine"):  # the 2B sees the ten best of the first pass
                top = np.argsort(-fused_scores(m, c, keep), 1, kind="stable")[:, :10]
                m["rr2"] = np.full(keep.shape, np.nan)
                np.put_along_axis(m["rr2"], top, np.take_along_axis(second[q], top, 1), 1)
                m["rr2"][~keep] = np.nan
                c["refine"] = cfg["refine"]
            s = fused_scores(m, c, keep)
            order, gap = settle(s, [ids[i] for i in q], c), -np.diff(-np.sort(-s, 1)[:, :2], axis=1)[:, 0]
            for n, i in enumerate(q):
                j = ids[i].index(gt[i]) if gt[i] in ids[i] else -1
                out.append((int((order[n] == j).argmax()) + 1 if j >= 0 else int(keep[n].sum()) + 1, video(gt[i]),
                            video(ids[i][order[n][0]]) == video(gt[i]), gap[n]))
        rank, vid, same, gap = map(np.array, zip(*out))
        return rank, vid, same, gap

    def ci(a, b, v):
        d, (u, inv) = 100 * (1 / b - 1 / a), np.unique(v, return_inverse=True)
        ix = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
        m = np.bincount(inv, d)[ix].sum(1) / np.bincount(inv)[ix].sum(1)
        return "%+.2f [%+.2f, %+.2f]" % (d.mean(), *np.percentile(m, [2.5, 97.5]))

    no_match = {**CFG, "strength": 0, "final": False}
    print(f"rival = {which}. mAP with 0 | 1 | 4 same-video rivals")
    for name, cfg, first in (("M2", {"w": 0.0, "weights": {"rr8": 0.0}}, "m2"), ("M5 without matching", no_match, "pool"), ("M5", CFG, "pool")):
        print(f"  {name:20s}", " | ".join("%.2f" % (100 * np.mean(1 / run(n, cfg, first)[0])) for n in (0, 1, 4)))
    for name, a, b in (("matching (CH-SIA + prices)", no_match, CFG), ("2B step", {**CFG, "refine": {}}, CFG)):
        print(f"  gain of {name}:", " | ".join(ci(run(n, a)[0], (x := run(n, b))[0], x[1]) for n in (0, 1, 4)))
    rank, _, same, gap = run(1, CFG)
    wrong, sure = rank > 1, np.argsort(gap)
    print(f"  M5, 1 rival: {wrong.sum()} of {len(rank)} wrong at rank 1, {(wrong & same).sum()} of them pick the rival; if those were fixed mAP "
          f"{100 * np.mean(1 / np.where(same, 1, rank)):.2f}; the 30% least sure queries hold {100 * wrong[sure[: int(0.3 * len(rank))]].sum() / wrong.sum():.0f}% of the errors")
    margin = {}
    for r in rival:
        for i, g in enumerate(gt):
            if r.get(g) and g in ids[i] and r[g] in ids[i]:
                margin[(g, r[g])] = base["rr8"][i][ids[i].index(g)] - base["rr8"][i][ids[i].index(r[g])]
    m = np.array([(margin[(a, b)], margin[(b, a)]) for a, b in margin if a < b and (b, a) in margin])
    alone, rho, nd = np.mean(m > 0), np.corrcoef(m.T)[0, 1], NormalDist()
    print(f"  8B on {len(m)} pairs: each query alone {100 * alone:.1f}% right, pair decided jointly {100 * np.mean(m.sum(1) > 0):.1f}%; "
          f"margin correlation {rho:.2f}; theory {100 * nd.cdf(nd.inv_cdf(alone) * sqrt(2 / (1 + rho))):.1f}%")


if __name__ == "__main__":
    {"pairs": pairs, "sizes": sizes, "m6": m6, "recall": recall, "rivals": rivals}[sys.argv[1]](*sys.argv[2:])
