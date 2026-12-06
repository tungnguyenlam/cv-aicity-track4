# CV Project — AI City Challenge Track 4

Computer Vision project using the `AICityChallengeTrack4` dataset (~100 GB).

## Environment Workflow

| Environment | Use Case | Dataset Source |
| :--- | :--- | :--- |
| **Mac mini (16 GB RAM)** | Code dev, unit tests, 1-batch sanity checks | Local `data/mini/` subset (~1–2 GB) |
| **Free Kaggle (Dual T4)** | Small experiments (30h/wk, ~20 GB scratch) | Private Kaggle Dataset (`mini` subset) |
| **Free / Pro Colab (L4 / A100)** | Full training & evaluation | Mounted Drive → local NVMe `/content/data` (or sharded `gdown` fallback) |

## Dataset Setup on Colab

1. **Recommended (Drive Mount → Local NVMe Copy):**
   Mount Google Drive and copy/extract needed splits to `/content/data` instead of training directly over Drive FUSE:
   ```bash
   bash scripts/sync_data.sh --mode drive-copy --src /content/drive/MyDrive/05_SharedResources/AICityChallengeTrack4 --dst /content/data
   ```
2. **Fallback (Share Link via `gdown`):**
   Use only for a `mini` subset or sharded archives to avoid Drive 24h download quota limits and Colab disk overflow.
   ```bash
   bash scripts/sync_data.sh --mode gdown --file-id <GDRIVE_FILE_ID> --dst /content/data
   ```

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
