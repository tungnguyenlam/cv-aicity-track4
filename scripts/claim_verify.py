"""Discriminative claim verification on top of M5 + zoom (inference only, no training).

Error analysis of M5_zoom on ucc (2026-12-27): of 87 rank-1 errors, 58 have the GT in the top-5, and in 45 % the wrong
pick's own caption differs from the query in a colour / clothing attribute ("the other in a dark shirt" vs "white
shirt"). One whole-caption yes/no score lets a single wrong attribute drown in a long description. Here:

1. ``topk``    each query's top-5 under the frozen M5_zoom config -> ``pool_<d>@top5z.json``
2. ``claims``  a text LLM (Qwen3-8B, vLLM) splits every query into short checkable statements, one per person
               (clothing + action kept together) or scene element -> ``claims_<d>.json``
3. ``pool``    one record per (query, claim) with the query's top-5 images -> ``pool_<d>@claims.json``; score it with
               ``m5_gpu.py score --job <d>@claims:<cache>:5:768`` (Qwen3-VL-Reranker-8B, claim as the query text)
4. ``agg``     per candidate, claims are combined with weights that grow with how much the claim's logit differs
               across that query's 5 candidates: statements every candidate satisfies alike ("a busy street") count
               ~0, the one that separates look-alikes counts most -> ``claimagg_<mode>_<d>.jsonl``
5. ``eval``    add the aggregated score to the frozen M5_zoom config (one new weight, picked on ucc-1f half A),
               report half B, check the frozen choice on the holdout ``ucc@h``, rank-1 change share
6. ``export``  PAB2026 answer file with the frozen config; prints the share of rank-1 changes vs M5_zoom

Run end to end with ``scripts/local_m5_claims.sh`` (after ``scripts/local_m5_zoom.sh``). Result (2026-12-28): ``eval``
picks the best non-zero weight (contrast, 0.25); on ucc-1f half B it was -0.07 [-0.33, +0.13] and on the holdout
-0.33 [-0.65, -0.07], i.e. weight 0 would have been the offline choice, but the PAB2026 server gave 96.74 vs
96.54 for M5_zoom (submission ``M5zoom_claims``, 21 rank-1 changes).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# second_look (scipy) is imported lazily: the claims step runs in the vLLM env

DATASETS = ("ucc", "ucc@h", "pab2026")
MODES = ("contrast", "mean")
PROMPT = """Split the description of a surveillance camera image into short statements that can each be checked by looking at the image.
Rules:
- One statement per person: keep that person's clothing, colours, carried objects and action together in the same statement.
- One statement per other important element (vehicle, object, place, on-screen text or time stamp).
- Copy the attribute words of the description exactly; do not add details.
- Leave out guesses and impressions ("possibly", "appears to", "suggesting", "the atmosphere"), and statements about image quality.
- Each statement must make sense on its own, e.g. "a person in a red shirt and dark pants is walking".
- At most 6 statements.
Answer with a JSON list of strings only.

Description: {caption}"""


def zoom_args(a: argparse.Namespace) -> argparse.Namespace:
    o = a.out_dir
    return argparse.Namespace(out_dir=o, pool="all", scores=[f"up8={o}/zoom8_768u", f"up2={o}/zoom2_768u"])


def zoom_cfg(a: argparse.Namespace, name: str) -> dict:
    cfg = json.loads((Path(a.out_dir) / "m5zoom_config.json").read_text())["cfg"]
    if name == "ucc@h":  # the 2B first pass was never run on the holdout (as in second_look.py verify)
        cfg = {**cfg, "refine": {k: v for k, v in cfg["refine"].items() if k != "rr2"}}
    return cfg


def load_zoom(a: argparse.Namespace, name: str):
    from scripts.second_look import Data, scorers

    d = Data(zoom_args(a), name)
    scorers(zoom_args(a), d)
    return d, zoom_cfg(a, name)


# ----------------------------------------------------------------------------- 1-3: top-5, claims, claim pool


def topk(a: argparse.Namespace) -> None:
    for name in a.datasets.split(","):
        d, cfg = load_zoom(a, name)
        order = d.run(cfg)[1]
        recs = [{**r, "candidates": [r["candidates"][j] for j in order[i] if d.keep[i, j]][: a.k]}
                for i, r in enumerate(d.recs)]
        Path(a.out_dir, f"pool_{name}@top5z.json").write_text(json.dumps({"meta": {"k": a.k}, "records": recs}))
        msg = f"{name}: {len(recs)} queries, top-{a.k}"
        if name.startswith("ucc"):
            r = d.ranks(order)
            msg += f"; rank-1 errors {int((r > 1).sum())}, of them GT in top-{a.k}: {int(((r > 1) & (r <= a.k)).sum())}"
        print(msg)


def parse_claims(text: str, caption: str) -> list[str]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\[.*\]", text, flags=re.S)
    try:
        out = [str(x).strip() for x in json.loads(m.group(0))] if m else []
    except json.JSONDecodeError:
        out = []
    out = [x for x in out if 3 <= len(x.split()) <= 40][:6]
    return out or [caption]  # fallback: the whole caption as one claim


def claims(a: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    todo = {}
    for name in a.datasets.split(","):
        path = Path(a.out_dir, f"claims_{name}.json")
        if path.is_file():
            continue
        recs = json.loads(Path(a.out_dir, f"pool_{name}@top5z.json").read_text())["records"]
        todo[name] = (path, recs)
    if not todo:
        return
    llm = LLM(a.llm, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=a.gpu_mem, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=300)
    for name, (path, recs) in todo.items():
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(caption=r["caption_raw"])}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for r in recs]
        outs = llm.generate(prompts, sp)
        res = {r["query_id"]: parse_claims(o.outputs[0].text, r["caption_raw"]) for r, o in zip(recs, outs)}
        path.write_text(json.dumps(res, indent=1))
        n = [len(v) for v in res.values()]
        fb = sum(1 for r in recs if res[r["query_id"]] == [r["caption_raw"]])
        print(f"{name}: {len(res)} queries, claims per query mean {np.mean(n):.2f} (min {min(n)}, max {max(n)}), fallback {fb}")


def pool(a: argparse.Namespace) -> None:
    for name in a.datasets.split(","):
        recs = json.loads(Path(a.out_dir, f"pool_{name}@top5z.json").read_text())["records"]
        cl = json.loads(Path(a.out_dir, f"claims_{name}.json").read_text())
        out = [{"query_id": f"{r['query_id']}#c{j}", "caption_raw": c, "caption": c, "candidates": r["candidates"]}
               for r in recs for j, c in enumerate(cl[r["query_id"]])]
        Path(a.out_dir, f"pool_{name}@claims.json").write_text(json.dumps({"records": out}))
        print(f"{name}: {len(out)} claim records, {sum(len(r['candidates']) for r in out)} pairs")


# ----------------------------------------------------------------------------- 4: aggregate


def aggregate(lg: np.ndarray, mode: str) -> np.ndarray:
    """``lg`` = claim logits ``(C, K)`` for one query's K candidates -> one score per candidate."""
    d = lg - lg.mean(1, keepdims=True)
    if mode == "mean":
        return d.mean(0)
    # contrast: weight each claim by its spread over the candidates (claims all candidates satisfy alike get ~0)
    w = lg.std(1)
    return (w[:, None] * d).sum(0) / (w.sum() + 1e-6)


def agg(a: argparse.Namespace) -> None:
    from src.rerank.qwen_reranker import RerankScoreCache

    for name in a.datasets.split(","):
        recs = json.loads(Path(a.out_dir, f"pool_{name}@top5z.json").read_text())["records"]
        cl = json.loads(Path(a.out_dir, f"claims_{name}.json").read_text())
        cache = RerankScoreCache(Path(a.out_dir, f"claim8_{name}.jsonl"))._entries
        rows = {m: [] for m in MODES}
        for r in recs:
            gids = [c["gallery_id"] for c in r["candidates"]]
            lg = np.array([[float(cache[(f"{r['query_id']}#c{j}", g)]["logit"]) for g in gids]
                           for j in range(len(cl[r["query_id"]]))])
            for m in MODES:
                rows[m] += [{"query_id": r["query_id"], "gallery_id": g, "logit": float(s)}
                            for g, s in zip(gids, aggregate(lg, m))]
        for m in MODES:
            with open(Path(a.out_dir, f"claimagg_{m}_{name}.jsonl"), "w") as f:
                f.writelines(json.dumps(x) + "\n" for x in rows[m])
        print(f"{name}: aggregated {len(recs)} queries")


# ----------------------------------------------------------------------------- 5-6: eval, export


def with_claims(a: argparse.Namespace, name: str, mode: str):
    d, cfg = load_zoom(a, name)
    d.add("cl", d.cache(Path(a.out_dir, f"claimagg_{mode}_{name}.jsonl")), Path(a.out_dir, f"pool_{name}@top5z.json"))
    return d, cfg


def add_cl(cfg: dict, v: float) -> dict:
    return {**cfg, "refine": {**cfg["refine"], **({"cl": v} if v else {})}}


def evaluate(a: argparse.Namespace) -> None:
    from scripts.second_look import GRID, delta, metrics

    lines, best = [], None
    for mode in MODES:
        d, cfg = with_claims(a, "ucc", mode)
        A, B = d.video % 2 == 0, d.video % 2 == 1
        r0 = d.ranks(d.run(cfg)[1])
        if not lines:
            lines = [f"ucc-1f, {len(r0)} queries; base = M5_zoom (submitted, 96.54)", "",
                     "| mode | cl weight | mAP | R@1 | R@5 | R@10 | delta A | delta B [95% CI] |", "|---|---|---|---|---|---|---|---|",
                     f"| M5_zoom | 0 | {metrics(r0)} | | |"]
        for v in GRID[1:]:
            c = add_cl(cfg, v)
            r = d.ranks(d.run(c)[1])
            da, db = delta(d, r0, r, A), delta(d, r0, r, B)
            lines.append(f"| {mode} | {v} | {metrics(r)} | {da[0]:+.2f} | {db[0]:+.2f} [{db[1]:+.2f}, {db[2]:+.2f}] |")
            if best is None or da[0] > best["A"][0] + 1e-9:
                o0, o1 = d.run(cfg)[1][:, 0], d.run(c)[1][:, 0]
                best = {"mode": mode, "v": v, "A": da, "B": db, "cfg": c, "change": float(np.mean(o0 != o1)),
                        "better": int((r < r0).sum()), "worse": int((r > r0).sum())}
    lines += ["", f"picked on half A: mode {best['mode']}, cl weight {best['v']} -> half B {best['B'][0]:+.2f} "
              f"[{best['B'][1]:+.2f}, {best['B'][2]:+.2f}]; rank-1 changed on {100 * best['change']:.1f}% of ucc-1f queries "
              f"(better {best['better']}, worse {best['worse']})"]
    # frozen choice on the holdout
    d, cfg = with_claims(a, "ucc@h", best["mode"])
    r0, r1 = d.ranks(d.run(cfg)[1]), d.ranks(d.run(add_cl(cfg, best["v"]))[1])
    x = delta(d, r0, r1, np.ones(len(r0), dtype=bool))
    lines += [f"holdout ucc@h ({len(r0)} videos): M5_zoom {metrics(r0)} -> {metrics(r1)}; delta {x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]; "
              f"better {int((r1 < r0).sum())}, worse {int((r1 > r0).sum())}"]
    text = "\n".join(lines) + "\n"
    Path(a.out_dir, "claims_report.md").write_text(text)
    Path(a.out_dir, "claims_config.json").write_text(json.dumps({**best, "cfg": best["cfg"], "holdout": x}, indent=1))
    print(text)


def export(a: argparse.Namespace) -> None:
    from src.eval.submission import export_submission, validate_submission

    conf = json.loads(Path(a.out_dir, "claims_config.json").read_text())
    d, cfg = with_claims(a, "pab2026", conf["mode"])
    base, order = d.run(cfg)[1], d.run(add_cl(cfg, conf["v"]))[1]
    ranking = {r["query_id"]: [d.ids[i][j] for j in order[i][:10]] for i, r in enumerate(d.recs)}
    dst = Path(a.out_dir, "sub_m5claims")
    dst.mkdir(parents=True, exist_ok=True)
    _, zp = export_submission(ranking, a.query_index, dst, topk=10)
    rep = validate_submission(zp, a.query_index)
    ch = base[:, 0] != order[:, 0]
    rep.update(unique_top1=len({v[0] for v in ranking.values()}), top1_changed_vs_m5zoom=int(ch.sum()),
               top1_changed_vs_m5zoom_pct=round(100 * float(ch.mean()), 1), ucc_change_pct=round(100 * conf["change"], 1),
               mode=conf["mode"], cl_weight=conf["v"])
    (dst / "predict_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("topk", "claims", "pool", "agg", "eval", "export"))
    p.add_argument("--out-dir", default="runs/m5")
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--llm", default="Qwen/Qwen3-8B")
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--query-index", default="data/audit/query_index.txt")
    a = p.parse_args()
    {"topk": topk, "claims": claims, "pool": pool, "agg": agg, "eval": evaluate, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
