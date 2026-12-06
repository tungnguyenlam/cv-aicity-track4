"""Environment-aware dataset and checkpoint path resolution."""

import os
from pathlib import Path


def resolve_data_dir(explicit_path: str | None = None) -> Path:
    """Return the active dataset directory for local Mac, Colab NVMe, Drive, or Kaggle."""
    if explicit_path:
        return Path(explicit_path)

    env_override = os.environ.get("AICITY_DATA_DIR")
    if env_override:
        return Path(env_override)

    candidates = [
        Path("/content/data/AICityChallengeTrack4"),  # Colab local NVMe (preferred on Colab)
        Path("/kaggle/input/aicity-track4-mini"),     # Kaggle mounted dataset
        Path("/content/drive/MyDrive/05_SharedResources/AICityChallengeTrack4"),  # Drive fallback
        Path("./data/AICityChallengeTrack4"),         # Local Mac mini
    ]
    for path in candidates:
        if path.exists():
            return path

    return Path("./data/AICityChallengeTrack4")
