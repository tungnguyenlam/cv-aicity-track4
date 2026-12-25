"""Share team models through ONE Hugging Face model repo (registry: configs/hf_models.yaml).

Every model lives in its own folder of the shared repo (`hub_repo` in the registry): m1/, m2/, ...
The repo README is an index of all models; each folder has its own README card.

  python scripts/hf_models.py list                      # models on the Hub: checkpoints, sizes, cards
  python scripts/hf_models.py pull m2                   # -> runs/m2/checkpoint_latest.pt (+ config, metrics)
  python scripts/hf_models.py pull m2 --step 2500       # an intermediate checkpoint instead
  python scripts/hf_models.py push m3 --run-dir runs/m3 # upload latest ckpt + config + metrics, refresh cards
  python scripts/hf_models.py cards                     # regenerate and upload all cards (index + per model)
  python scripts/hf_models.py visibility public         # or private (applies to the whole repo)

Pulling from the public repo needs no token. push/cards/visibility need HF_TOKEN with write access
(read from the environment or the gitignored .env).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs" / "hf_models.yaml"
RUN_FILES = ("config.yaml", "metrics.jsonl")


def load_env(path: Path = ROOT / ".env") -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def load_registry(path: Path = REGISTRY) -> dict:
    return yaml.safe_load(path.read_text())


def get_model(reg: dict, name: str) -> dict:
    if name not in reg["models"]:
        sys.exit(f"unknown model {name!r}; registry has: {', '.join(reg['models'])}")
    return reg["models"][name]


def _front_matter(reg: dict, base_models: list[str]) -> str:
    bm = "\n".join(f"- {b}" for b in sorted(set(base_models)))
    return f"""---
base_model:
{bm}
library_name: pytorch
tags:
- text-to-image-retrieval
- person-retrieval
- siglip2
- dora
- aicity2026
datasets:
- {reg['dataset_repo']}
---
"""


def _usage(name: str, m: dict, reg: dict) -> str:
    code = reg["code_repo"]
    return f"""```bash
git clone {code} && cd {code.rstrip('/').rsplit('/', 1)[-1]}
pip install -r requirements.txt
python scripts/hf_models.py pull {name}          # -> runs/{name}/{m['checkpoint']}
python scripts/predict_pab2026.py {m['predict_args']} --out-dir runs/sub_{name}
```"""


def render_model_card(name: str, m: dict, reg: dict) -> str:
    """{name}/README.md: one model's card."""
    rows = "\n".join(f"| {tier} | {v[0]:.2f} | {v[1]:.2f} |" for tier, v in m.get("results", {}).items())
    notes = f"\n{m['notes'].strip()}\n" if m.get("notes") else ""
    return f"""# {m['title']}

{m['summary'].strip()}

- **Base model:** [`{m['base_model']}`](https://huggingface.co/{m['base_model']})
- **Training:** {m['train']}
- **Inference:** {m['inference']}
- **Code:** {reg['code_repo']} (registry key `{name}`)
{notes}
## Results

| tier | mAP | R@1 |
|---|---|---|
{rows}

`val_syn_18x` is a held-out synthetic split, `ucc` is the PAB2025 real test set with ground truth, and
the PAB2026 numbers come from the official evaluation server.

## Files (in `{name}/`)

- `{m['checkpoint']}`: final weights (adapters + heads only, not the SigLIP2 backbone), plus optimizer/scheduler
  state for resuming and the training config under the `config` key.
- `checkpoint_step_*.pt`: intermediate checkpoints every 250 steps.
- `config.yaml`, `metrics.jsonl`: training config and per-step loss log.

## Usage

The checkpoint is a PyTorch pickle that loads into the code repo's `WiSEOrthoDoRA` wrapper; the backbone is
downloaded from `{m['base_model']}` at load time.

{_usage(name, m, reg)}
"""


def render_index_card(reg: dict) -> str:
    """Repo-root README.md: index of every model in the registry."""
    models = reg["models"]
    tiers: list[str] = []
    for m in models.values():
        tiers += [t for t in m.get("results", {}) if t not in tiers]
    head = "| model | folder | " + " | ".join(f"{t} mAP" for t in tiers) + " |"
    sep = "|---|---|" + "---|" * len(tiers)
    rows = []
    for name, m in models.items():
        res = m.get("results", {})
        cells = " | ".join(f"{res[t][0]:.2f}" if t in res else "-" for t in tiers)
        rows.append(f"| {m['title']} | [`{name}/`](https://huggingface.co/{reg['hub_repo']}/tree/main/{name}) | {cells} |")
    table = "\n".join([head, sep, *rows])
    first = next(iter(models))
    return f"""{_front_matter(reg, [m['base_model'] for m in models.values()])}
# AI City Challenge 2026 Track 4: team models

Text-to-image person retrieval checkpoints from {reg['code_repo']}. Each model lives in its own folder,
and each folder has its own README with training details, full results (mAP and R@1) and usage.

{table}

## Download

```bash
python scripts/hf_models.py list           # what is here
python scripts/hf_models.py pull {first}        # -> runs/{first}/checkpoint_latest.pt (+ config.yaml, metrics.jsonl)
```

Or without the code repo:

```python
from huggingface_hub import hf_hub_download
hf_hub_download("{reg['hub_repo']}", "{first}/checkpoint_latest.pt")
```
"""


def _api():
    from huggingface_hub import HfApi

    load_env()
    return HfApi(token=os.environ.get("HF_TOKEN"))


def cmd_list(reg: dict, _args: argparse.Namespace) -> None:
    api = _api()
    repo = reg["hub_repo"]
    info = api.model_info(repo, files_metadata=True)
    files = {s.rfilename: s.size or 0 for s in info.siblings}
    print(f"{repo}  ({'private' if info.private else 'public'})  https://huggingface.co/{repo}")
    for name in reg["models"]:
        mine = {f: s for f, s in files.items() if f.startswith(f"{name}/")}
        if not mine:
            print(f"  {name:4s} not uploaded yet")
            continue
        ckpts = sum(1 for f in mine if f.endswith(".pt"))
        card = "card" if f"{name}/README.md" in mine else "NO CARD"
        print(f"  {name:4s} {ckpts:3d} ckpts {sum(mine.values()) / 1e6:8.1f} MB  {card}")


def cmd_pull(reg: dict, args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download

    load_env()
    m = get_model(reg, args.name)
    out = Path(args.out_dir or ROOT / "runs" / args.name)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = f"checkpoint_step_{args.step:07d}.pt" if args.step else m["checkpoint"]
    tok = os.environ.get("HF_TOKEN") or None
    for fname in (ckpt, *RUN_FILES):
        try:
            cached = hf_hub_download(reg["hub_repo"], f"{args.name}/{fname}", token=tok)
        except Exception as exc:  # noqa: BLE001
            if fname == ckpt:
                raise
            print(f"skip {fname}: {type(exc).__name__}")
            continue
        dst = out / fname
        shutil.copyfile(cached, dst)
        print(f"{reg['hub_repo']}/{args.name}/{fname} -> {dst}")


def cmd_push(reg: dict, args: argparse.Namespace) -> None:
    api = _api()
    m = get_model(reg, args.name)
    run = Path(args.run_dir)
    if not (run / m["checkpoint"]).exists():
        sys.exit(f"{run / m['checkpoint']} not found")
    patterns = [m["checkpoint"], *RUN_FILES] + (["checkpoint_step_*.pt"] if args.all_steps else [])
    api.create_repo(reg["hub_repo"], repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(run), repo_id=reg["hub_repo"], path_in_repo=args.name,
                      allow_patterns=patterns, commit_message=f"push {args.name} from {run.name}")
    cmd_cards(reg, args)


def cmd_cards(reg: dict, args: argparse.Namespace) -> None:
    from huggingface_hub import CommitOperationAdd

    cards = {"README.md": render_index_card(reg)}
    cards |= {f"{n}/README.md": render_model_card(n, m, reg) for n, m in reg["models"].items()}
    if getattr(args, "dry_run", False):
        for path, text in cards.items():
            print(f"===== {path}\n{text}")
        return
    api = _api()
    ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=t.encode()) for p, t in cards.items()]
    api.create_commit(reg["hub_repo"], operations=ops, commit_message="update model cards")
    print(f"{len(ops)} cards -> https://huggingface.co/{reg['hub_repo']}")


def cmd_visibility(reg: dict, args: argparse.Namespace) -> None:
    _api().update_repo_settings(reg["hub_repo"], private=(args.mode == "private"))
    print(f"{reg['hub_repo']} -> {args.mode}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("pull")
    p.add_argument("name")
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    p = sub.add_parser("push")
    p.add_argument("name")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--all-steps", action="store_true", help="also upload checkpoint_step_*.pt")
    p = sub.add_parser("cards")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("visibility")
    p.add_argument("mode", choices=["public", "private"])
    args = ap.parse_args()
    cmds = {"list": cmd_list, "pull": cmd_pull, "push": cmd_push, "cards": cmd_cards, "visibility": cmd_visibility}
    cmds[args.cmd](load_registry(), args)


if __name__ == "__main__":
    main()
