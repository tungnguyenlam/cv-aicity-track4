# COMP3040/5030 Computer Vision — Text-Based Person Re-Identification (Sim2Real)

**AI City Challenge 2026 Track 4** (`AICityChallengeTrack4`, ~100 GB)  
**Course:** COMP3040/5030 Computer Vision (Fall 2026, VinUniversity — Instructor: Hieu Pham)

## Team
- **Do Nhu Trong**
- **Le Tang Phu Quy**
- **Ngo Duy Hieu**
- **Nguyen Lam Tung**

## Schedule & Deliverables (11:59 PM)
- **Two-page proposal:** Thu, Dec 10, 2026
- **Progress report:** Sat, Dec 19, 2026 *(work completed, preliminary results, challenges, remaining plan)*
- **Final presentation:** Tue, Jan 5, 2027
- **Final report:** Sat, Jan 9, 2027

## References & Baselines
- Challenge: https://www.aicitychallenge.org/2026-track4/
- Baseline repo: https://github.com/aiclub-uit/aicity2026-track4
- Related code (CMP): https://github.com/Shuyu-XJTU/CMP
- Papers: https://arxiv.org/html/2608.17044v1 | https://arxiv.org/pdf/2412.00692
- Dataset Drive folder: (shared privately with the team)

## Environment Workflow

| Environment | Use Case | Dataset Source |
| :--- | :--- | :--- |
| **Mac mini (16 GB RAM)** | Code dev, unit tests, 1-batch sanity checks | Local `data/mini/` subset (~1–5 GB) |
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
