"""Build the ``twin`` dev set: every query has exactly one rival image from the same video, as in the test set's design.

The dataset paper builds the test images as before/after pairs from one video, so the hardest rival of a query is the answer
of another query. Here: the two least similar frames (16 x 16 thumbnails) of each of the 1,064 PAB2025 ``ucc`` videos, each
with its own caption. The pair is fixed here, before any model has scored it. No PAB2026 data is read (challenge rule).

    python scripts/build_twin_dev.py --data data --out data/twin
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def thumb(path: Path) -> np.ndarray:
    x = np.asarray(Image.open(path).convert("RGB").resize((16, 16)), float).ravel()
    x -= x.mean()
    return x / (np.linalg.norm(x) + 1e-6)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="data/twin")
    a = p.parse_args()
    out, src = Path(a.out), Path(a.data) / "PAB2025"
    by_video = defaultdict(list)
    for line in (src / "annotation/test/ucc.json").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            by_video[r["image"].rsplit("_", 1)[0]].append(r)
    queries = []
    for n, v in enumerate(sorted(by_video)):
        rows = sorted(by_video[v], key=lambda r: r["image"])
        t = [thumb(src / r["image"]) for r in rows]
        sim, i, j = min((float(t[i] @ t[j]), i, j) for i, j in itertools.combinations(range(len(rows)), 2))
        for r, other in ((rows[i], rows[j]), (rows[j], rows[i])):
            cap = r["caption"][0] if isinstance(r["caption"], list) else r["caption"]
            queries.append({"qid": f"tw{n}_{r['image'].rsplit('_', 1)[1][:-4]}", "caption": cap, "gt": r["image"],
                            "rival": other["image"], "video": v, "thumb_sim": round(sim, 4)})
            dst = out / "images" / r["image"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / r["image"], dst)
    (out / "twin.json").write_text(json.dumps({"queries": queries, "gallery": [q["gt"] for q in queries]}))
    s = np.array([q["thumb_sim"] for q in queries[::2]])
    print(f"twin: {len(queries)} queries / images; pair similarity quartiles {np.percentile(s, [25, 50, 75]).round(3)}, "
          f"{(s > 0.95).mean():.1%} above 0.95; identical captions {sum(a['caption'] == b['caption'] for a, b in zip(queries[::2], queries[1::2]))}")


if __name__ == "__main__":
    main()
