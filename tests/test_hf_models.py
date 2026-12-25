import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hf_models", ROOT / "scripts" / "hf_models.py")
hf_models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf_models)


def test_registry_entries_complete():
    reg = hf_models.load_registry()
    assert reg["hub_repo"].count("/") == 1
    for name, m in reg["models"].items():
        assert "/" not in name, "registry keys are folder names in the shared repo"
        for key in ("title", "base_model", "summary", "checkpoint", "train", "inference", "predict_args"):
            assert m.get(key), f"{name} missing {key}"
        for tier, v in m.get("results", {}).items():
            assert len(v) == 2, f"{name}/{tier} must be [mAP, R@1]"


def test_model_cards_render():
    reg = hf_models.load_registry()
    for name, m in reg["models"].items():
        card = hf_models.render_model_card(name, m, reg)
        assert f"hf_models.py pull {name}" in card
        assert m["predict_args"] in card


def test_index_card_has_front_matter_and_every_model():
    reg = hf_models.load_registry()
    card = hf_models.render_index_card(reg)
    _, front, body = card.split("---\n", 2)
    meta = yaml.safe_load(front)
    assert set(meta["base_model"]) == {m["base_model"] for m in reg["models"].values()}
    for name in reg["models"]:
        assert f"[`{name}/`](https://huggingface.co/{reg['hub_repo']}/tree/main/{name})" in body
