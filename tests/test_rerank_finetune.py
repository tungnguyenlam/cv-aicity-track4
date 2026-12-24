"""CPU tests for the reranker fine-tuning pipeline (no model download)."""

from __future__ import annotations

import io
import json
import random
import tarfile
import zipfile

import numpy as np
import torch
from PIL import Image

from src.rerank.finetune import (
    GroupCollator,
    GroupDataset,
    ImageStore,
    cctv_degrade,
    cosine_lr,
    group_loss,
    group_metrics,
    load_train_rows,
    mine_hard_pool,
)


def _png(color: tuple[int, int, int], size: tuple[int, int] = (96, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format = "PNG")
    return buf.getvalue()


def _rows(n: int) -> list[dict]:
    return [{"image_id": f"0_{i}", "caption": f"caption {i}", "action_norm": "walk", "scene_norm": "street",
             "is_anomaly": False} for i in range(n)]


def _unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis = 1, keepdims = True)).astype(np.float32)


def test_mine_hard_pool_excludes_self_and_guards():
    rng = np.random.default_rng(0)
    V = _unit(rng.normal(size = (50, 16)))
    T = _unit(V + 0.05 * rng.normal(size = V.shape))
    # row 1 has the same caption as row 0 (false negative) and row 2 the same image (near duplicate)
    T[1] = T[0]
    V[2] = V[0]
    pool, stats = mine_hard_pool(T, V, [0, 5, 7], pool = 8, max_text_cos = 0.99, max_img_cos = 0.99)
    assert pool.shape == (3, 8)
    for row, a in zip(pool, [0, 5, 7]):
        assert a not in row
    assert 1 not in pool[0] and 2 not in pool[0]
    assert stats["guard_text_removed"] >= 1 and stats["guard_img_removed"] >= 1
    assert stats["pool_filled_min"] == 8
    # the pool is ordered by caption -> image similarity
    sims = T[5] @ V[pool[1]].T
    assert np.all(np.diff(sims) <= 1e-6)


class _FakeStore:
    def __init__(self, n: int) -> None:
        self.n = n

    def __contains__(self, image_id: str) -> bool:
        return True

    def get(self, image_id: str) -> Image.Image:
        i = int(image_id.split("_")[1])
        return Image.new("RGB", (100, 80), (i % 255, 0, 0))


def test_group_dataset_structure_and_determinism():
    rows = _rows(40)
    anchors = [3, 10, 20]
    pool = np.array([[r for r in range(40) if r != a][:12] for a in anchors])
    twins = {"0_3": ["0_30", "0_31"]}
    ds = GroupDataset(rows, anchors, pool, _FakeStore(40), group_size = 6, hard_top = 12, cf_twins = twins,
                      cf_prob = 1.0, n_random = 1, aug_prob = 0.0, seed = 1)
    item = ds[0]
    assert item["ids"][0] == "0_3" and len(item["ids"]) == 6 and len(set(item["ids"])) == 6
    assert item["ids"][1] in ("0_30", "0_31")
    assert item["caption"] == "caption 3"
    assert all(im.size[0] % 32 == 0 and im.size[1] % 32 == 0 for im in item["images"])
    # same epoch -> same negatives; a new epoch resamples; fixed groups never change
    assert ds[0]["ids"] == item["ids"]
    ds.epoch = 1
    assert any(ds[i]["ids"] != GroupDataset(rows, anchors, pool, _FakeStore(40), group_size = 6, hard_top = 12,
                                            cf_twins = twins, cf_prob = 1.0, aug_prob = 0.0, seed = 1)[i]["ids"]
               for i in range(3))
    fixed = GroupDataset(rows, anchors, pool, _FakeStore(40), group_size = 6, fixed = True, seed = 1)
    a = fixed[1]["ids"]
    fixed.epoch = 5
    assert fixed[1]["ids"] == a


def test_group_dataset_fills_with_random_when_pool_is_short():
    rows = _rows(10)
    pool = np.full((1, 4), -1)
    pool[0, 0] = 2
    ds = GroupDataset(rows, [0], pool, _FakeStore(10), group_size = 5, n_random = 0, cf_prob = 0.0, aug_prob = 0.0)
    ids = ds[0]["ids"]
    assert len(ids) == 5 and len(set(ids)) == 5 and "0_2" in ids and ids[0] == "0_0"


def test_group_loss_and_metrics():
    logits = torch.tensor([5.0, 1.0, 0.0, 1.0, 9.0, 0.0])
    loss, parts = group_loss(logits, n_groups = 2, group_size = 3)
    assert parts["acc"] == 0.5
    ref = torch.nn.functional.cross_entropy(logits.view(2, 3), torch.zeros(2, dtype = torch.long))
    assert abs(float(loss) - float(ref)) < 1e-6
    loss_b, parts_b = group_loss(logits, 2, 3, bce_weight = 1.0)
    assert float(loss_b) > float(loss) and parts_b["bce"] > 0
    m = group_metrics([np.array([3.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0])])
    assert m == {"acc": 50.0, "mrr": round(100 * (1 + 1 / 3) / 2, 2), "n": 2}


def test_group_loss_gradient_raises_positive():
    logits = torch.zeros(4, requires_grad = True)
    loss, _ = group_loss(logits, 1, 4)
    loss.backward()
    assert logits.grad[0] < 0 and torch.all(logits.grad[1:] > 0)


def test_image_store_zip_and_tar(tmp_path):
    zp = tmp_path / "core.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("images/0_1.webp", _png((255, 0, 0)))
        zf.writestr("images/0_2.webp", _png((0, 255, 0)))
        zf.writestr("annotations.jsonl", "".join(json.dumps(r) + "\n" for r in _rows(3)[1:]))
    store = ImageStore.from_zip(zp)
    assert len(store) == 2 and "0_1" in store
    assert store.get("0_2").getpixel((0, 0)) == (0, 255, 0)
    rows = load_train_rows(zip_path = zp)
    assert [r["image_id"] for r in rows] == ["0_1", "0_2"]

    tdir = tmp_path / "tars"
    tdir.mkdir()
    with tarfile.open(tdir / "train-00000.tar", "w") as tf:
        for name, data in (("0_7.webp", _png((0, 0, 255))), ("0_7.json", json.dumps(_rows(8)[7]).encode())):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    tstore = ImageStore.from_tars(tdir)
    assert tstore.get("0_7").getpixel((5, 5)) == (0, 0, 255)
    assert load_train_rows(tar_dir = tdir)[0]["caption"] == "caption 7"


def test_cctv_degrade_keeps_size_and_mode():
    im = Image.new("RGB", (120, 90), (10, 200, 30))
    out = cctv_degrade(im, random.Random(0))
    assert out.size == (120, 90) and out.mode == "RGB"


def test_cosine_lr_schedule():
    assert cosine_lr(0, 100, 10) == 0.1
    assert cosine_lr(9, 100, 10) == 1.0
    assert abs(cosine_lr(10, 100, 10) - 1.0) < 1e-9
    assert cosine_lr(100, 100, 10) < 1e-9


class _FakeProcessor:
    def __init__(self) -> None:
        self.calls = []

    def apply_chat_template(self, conversations, tokenize, add_generation_prompt, return_dict, return_tensors,
                            processor_kwargs = None):
        self.calls.append(conversations)
        return {"input_ids": torch.zeros(len(conversations), 3, dtype = torch.long)}


def test_group_collator_flattens_groups_in_order():
    proc = _FakeProcessor()
    img = Image.new("RGB", (64, 64))
    groups = [{"caption": "a", "images": [img] * 3, "ids": ["1", "2", "3"]},
              {"caption": "b", "images": [img] * 3, "ids": ["4", "5", "6"]}]
    batch = GroupCollator(proc, "inst")(groups)
    assert batch["n_groups"] == 2 and batch["group_size"] == 3
    convs = proc.calls[0]
    assert len(convs) == 6
    texts = [c[1]["content"][2]["text"] for c in convs]
    assert texts == ["a"] * 3 + ["b"] * 3
    assert convs[0][1]["content"][0]["text"] == "<Instruct>: inst"
