"""Per-source Platt logistic calibration for Stage-1 and Stage-2 scores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import expit


class PlattCalibrator:
    """Logistic calibration ``P(y=1 | s) = sigmoid(a * s + b)`` per score source.

    Separate ``(a, b)`` parameters are fit for each named source (typically
    ``"stage1"`` cosine similarities and ``"stage2"`` VLM reranker logits) on
    held-out validation pairs so scores share a calibrated probability scale
    before downstream CH-SIA assignment.
    """

    def __init__(self, params: dict[str, tuple[float, float]] | None = None) -> None:
        self.params: dict[str, tuple[float, float]] = {}
        if params:
            for src, pair in params.items():
                if not isinstance(src, str) or not src:
                    raise ValueError(f"Source name must be a non-empty string, got {src!r}.")
                a, b = pair
                self.params[src] = (float(a), float(b))

    def fit(
        self,
        scores: ArrayLike,
        labels: ArrayLike,
        source: str = "stage1",
    ) -> PlattCalibrator:
        """Fit Platt scaling ``(a, b)`` for ``source`` using Lin et al. (2007) targets."""
        if not isinstance(source, str) or not source:
            raise ValueError(f"source must be a non-empty string, got {source!r}.")

        s = np.asarray(scores, dtype=np.float64).ravel()
        y = np.asarray(labels, dtype=np.float64).ravel()
        if s.size == 0 or s.shape != y.shape:
            raise ValueError(
                f"scores and labels must be non-empty with matching shapes, got {s.shape} and {y.shape}."
            )
        if not (np.all(np.isfinite(s)) and np.all(np.isfinite(y))):
            raise ValueError("scores and labels must be finite (no NaN or Inf).")
        if not np.all((y == 0.0) | (y == 1.0)):
            raise ValueError("labels must be binary {0, 1}.")

        n_pos = int(np.sum(y == 1.0))
        n_neg = int(np.sum(y == 0.0))
        if n_pos == 0 or n_neg == 0:
            raise ValueError("labels must contain at least one positive and one negative sample.")

        # Lin et al. (2007) finite-sample target smoothing prevents divergence on separable data
        # without applying arbitrary L2 shrinkage that distorts small-scale cosine scores.
        t_pos = (n_pos + 1.0) / (n_pos + 2.0)
        t_neg = 1.0 / (n_neg + 2.0)
        targets = np.where(y == 1.0, t_pos, t_neg)

        s_std = float(np.std(s))
        s_mean = float(np.mean(s))
        if s_std < 1e-12:
            p_mean = float(np.mean(targets))
            b_only = float(np.log(p_mean / (1.0 - p_mean)))
            self.params[source] = (0.0, b_only)
            return self

        s_norm = (s - s_mean) / s_std

        def nll_and_grad(ab: np.ndarray) -> tuple[float, np.ndarray]:
            a_n, b_n = float(ab[0]), float(ab[1])
            z = a_n * s_norm + b_n
            loss = float(np.sum(np.logaddexp(0.0, z) - targets * z))
            diff = expit(z) - targets
            grad = np.array([np.sum(diff * s_norm), np.sum(diff)], dtype=np.float64)
            return loss, grad

        pos_mean = float(np.mean(s_norm[y == 1.0]))
        neg_mean = float(np.mean(s_norm[y == 0.0]))
        a0 = 1.0 if pos_mean >= neg_mean else -1.0
        res = minimize(
            nll_and_grad,
            x0=np.array([a0, 0.0], dtype=np.float64),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-9, "maxiter": 200},
        )
        a_norm, b_norm = float(res.x[0]), float(res.x[1])
        a_orig = a_norm / s_std
        b_orig = b_norm - a_orig * s_mean
        self.params[source] = (float(a_orig), float(b_orig))
        return self

    def predict_proba(self, scores: ArrayLike, source: str = "stage1") -> np.ndarray:
        """Transform raw ``scores`` from ``source`` into calibrated probabilities in ``(0, 1)``."""
        if source not in self.params:
            raise ValueError(
                f"PlattCalibrator is not fitted for source {source!r}; fitted sources: {sorted(self.params)}."
            )
        a, b = self.params[source]
        s_arr = np.asarray(scores, dtype=np.float64)
        if not np.all(np.isfinite(s_arr)):
            raise ValueError("scores must be finite (no NaN or Inf).")
        return np.asarray(expit(a * s_arr + b), dtype=np.float64)

    def get_params(self, source: str) -> tuple[float, float]:
        """Return ``(a, b)`` parameters for a fitted source."""
        if source not in self.params:
            raise ValueError(f"PlattCalibrator is not fitted for source {source!r}.")
        return self.params[source]

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialize calibration parameters to a JSON string (and optionally write to disk)."""
        payload: dict[str, Any] = {
            "sources": {
                src: {"a": float(a), "b": float(b)}
                for src, (a, b) in sorted(self.params.items())
            }
        }
        text = json.dumps(payload, indent=2)
        if path is not None:
            out_path = Path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text + "\n", encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, json_or_path: str | Path) -> PlattCalibrator:
        """Load a ``PlattCalibrator`` from a JSON file path or raw JSON string."""
        if isinstance(json_or_path, Path):
            raw = json_or_path.read_text(encoding="utf-8")
        elif isinstance(json_or_path, str):
            stripped = json_or_path.lstrip()
            if stripped.startswith("{"):
                raw = json_or_path
            else:
                path = Path(json_or_path)
                if not path.is_file():
                    raise FileNotFoundError(f"Calibration JSON file not found: {path}")
                raw = path.read_text(encoding="utf-8")
        else:
            raise TypeError(f"Expected str or Path, got {type(json_or_path).__name__}.")

        data = json.loads(raw)
        sources = data.get("sources", data)
        if not isinstance(sources, dict):
            raise ValueError("Invalid calibration JSON structure.")

        parsed: dict[str, tuple[float, float]] = {}
        for src, vals in sources.items():
            if isinstance(vals, dict) and "a" in vals and "b" in vals:
                parsed[str(src)] = (float(vals["a"]), float(vals["b"]))
            elif isinstance(vals, (list, tuple)) and len(vals) == 2:
                parsed[str(src)] = (float(vals[0]), float(vals[1]))
            else:
                raise ValueError(f"Invalid parameters for source {src!r}: {vals!r}")
        return cls(params=parsed)
