"""Build the ``dev`` set: real queries in a large real gallery, with no PAB2026 image, query or output (challenge rule).

Queries (one correct image each):
    ucc   1,064  one frame of every PAB2025 ucc video (frame index rotates over videos), its own caption
    coco  1,000  COCO val2017 images with a clearly visible person; query = the five human captions joined
Gallery: all query images plus COCO train2017 person images up to ``--size``. Every image is reduced to ``--side`` px (the
ucc frame size), so resolution does not give the source away.

    python scripts/build_real_dev.py --data data --out data/dev
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ANN = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def person_images(ann: dict, min_area: float) -> list[int]:
    """Images whose largest non-crowd person box covers at least ``min_area`` of the image."""
    size = {i["id"]: i["width"] * i["height"] for i in ann["images"]}
    best: dict[int, float] = defaultdict(float)
    for a in ann["annotations"]:
        if a["category_id"] == 1 and not a["iscrowd"]:
            best[a["image_id"]] = max(best[a["image_id"]], a["bbox"][2] * a["bbox"][3] / size[a["image_id"]])
    return sorted(i for i, v in best.items() if v >= min_area)


def save(img: Image.Image, path: Path, side: int) -> None:
    img = img.convert("RGB")
    s = side / max(img.size)
    if s < 1:
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BICUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=92)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="data/dev")
    p.add_argument("--size", type=int, default=36000)
    p.add_argument("--n-coco", type=int, default=1000)
    p.add_argument("--side", type=int, default=320)
    p.add_argument("--min-area", type=float, default=0.04)
    p.add_argument("--threads", type=int, default=96)
    a = p.parse_args()
    out, data = Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    rows = [json.loads(l) for l in (data / "PAB2025/annotation/test/ucc.json").read_text().splitlines() if l.strip()]
    by_video = defaultdict(list)
    for r in rows:
        by_video[r["image"].rsplit("_", 1)[0]].append(r)
    q = []
    for n, v in enumerate(sorted(by_video)):
        r = sorted(by_video[v], key=lambda x: x["image"])[n % len(by_video[v])]
        cap = r["caption"][0] if isinstance(r["caption"], list) else r["caption"]
        save(Image.open(data / "PAB2025" / r["image"]), out / "images" / r["image"], a.side)
        q.append({"qid": f"ucc{n}", "source": "ucc", "caption": cap, "gt": r["image"], "group": v})
    print("ucc queries", len(q), flush=True)

    z = out / "ann.zip"
    if not z.is_file():
        urllib.request.urlretrieve(ANN, z)
    load = lambda n: json.loads(zipfile.ZipFile(z).read(f"annotations/{n}.json"))  # noqa: E731
    val = person_images(load("instances_val2017"), a.min_area)
    train = person_images(load("instances_train2017"), a.min_area)
    caps = defaultdict(list)
    for c in load("captions_val2017")["annotations"]:
        caps[c["image_id"]].append(c["caption"].strip().rstrip(".") + ".")
    val = [val[i] for i in rng.permutation(len(val))[: a.n_coco]]
    train = [train[i] for i in rng.permutation(len(train))[: a.size - len(q) - len(val)]]
    q += [{"qid": f"coco{i}", "source": "coco", "caption": " ".join(caps[i][:5]), "gt": f"coco/{i:012d}.jpg",
           "group": f"coco{i}"} for i in val]
    todo = [(f"val2017/{i:012d}.jpg", i) for i in val] + [(f"train2017/{i:012d}.jpg", i) for i in train]

    def get(t: tuple[str, int]) -> bool:
        dst = out / "images/coco" / f"{t[1]:012d}.jpg"
        if dst.is_file():
            return True
        for _ in range(4):
            try:
                raw = urllib.request.urlopen(f"http://images.cocodataset.org/{t[0]}", timeout=30).read()
                save(Image.open(io.BytesIO(raw)), dst, a.side)
                return True
            except Exception:  # noqa: BLE001 - retried, then counted as missing
                continue
        return False

    with ThreadPoolExecutor(a.threads) as ex:
        ok = list(ex.map(get, todo))
    if not all(ok[: len(val)]) or sum(ok) < 0.98 * len(ok):
        raise SystemExit(f"{len(ok) - sum(ok)} COCO images failed")
    gids = [x["gt"] for x in q if x["source"] == "ucc"] + [f"coco/{t[1]:012d}.jpg" for t, o in zip(todo, ok) if o]
    (out / "dev.json").write_text(json.dumps({"queries": q, "gallery": gids, "side": a.side}))
    print(f"dev: {len(q)} queries, {len(gids)} images", flush=True)


if __name__ == "__main__":
    main()
