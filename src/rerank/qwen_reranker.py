"""Resumable Qwen3-VL-Reranker-2B wrapper, JSONL cache, fusion, and CLI."""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from src.rerank.router import route_candidates

DEFAULT_RERANKER_MODEL_ID = "Qwen/Qwen3-VL-Reranker-2B"
DEFAULT_RERANK_INSTRUCT = (
    "Retrieve the pedestrian image that accurately matches the query's "
    "person appearance, scene, and specific normal or anomalous action."
)
SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query and the "
    'Instruct provided. Note that the answer can only be "yes" or "no".'
)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def _sigmoid(logit: float) -> float:
    clamped = max(-30.0, min(30.0, float(logit)))
    return float(1.0 / (1.0 + math.exp(-clamped)))


def int8_kwargs(device: torch.device | str) -> dict[str, Any]:
    """``LOAD_8BIT=1``: load the language layers in 8 bits so an 8B model fits a 15 GB T4; vision and heads stay fp16."""
    if os.environ.get("LOAD_8BIT") != "1" or torch.device(device).type != "cuda":
        return {}
    from transformers import BitsAndBytesConfig

    return {"device_map": {"": 0},
            "quantization_config": BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["visual", "lm_head"])}


def gpu_dtype() -> str:
    """bf16 where the GPU supports it natively (Ampere and newer), else fp16."""
    return "bfloat16" if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] >= 8 else "float16"


def resize_for_qwen3(im: Image.Image, max_side: int = 384, upscale: bool = False) -> Image.Image:
    """Resize image preserving aspect ratio with sides snapped to multiples of 32.

    ``upscale`` also enlarges smaller images to ``max_side``: same pixels, but more visual tokens to look at them.
    """
    w, h = im.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {(w, h)}")
    scale = max_side / max(w, h)
    if not upscale:
        scale = min(1.0, scale)
    nw = max(64, int(round(w * scale / 32.0)) * 32)
    nh = max(64, int(round(h * scale / 32.0)) * 32)
    return im.resize((nw, nh))


def _coerce_rgb_image(image_or_path: Image.Image | str | Path | bytes) -> Image.Image:
    """Convert PIL Image, path, or raw image bytes into an RGB PIL Image."""
    if isinstance(image_or_path, Image.Image):
        return image_or_path.convert("RGB")
    if isinstance(image_or_path, (bytes, bytearray)):
        with Image.open(io.BytesIO(image_or_path)) as im:
            return im.convert("RGB")
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as im:
            return im.convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(image_or_path).__name__}")


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_dtype(dtype: str | torch.dtype, device: torch.device) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    norm = str(dtype).strip().lower()
    if norm == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if device.type == "mps":
            return torch.float16
        return torch.float32
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if norm not in mapping:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose auto, bfloat16, float16, or float32.")
    return mapping[norm]


class RerankScoreCache:
    """Resumable JSONL cache keyed by ``(query_id, gallery_id)``."""

    def __init__(self, cache_path: str | Path) -> None:
        self.path = Path(cache_path)
        self._entries: dict[tuple[str, str], dict[str, Any]] = {}
        if self.path.exists():
            self.load()

    def load(self) -> int:
        """Reload all cached entries from disk, returning total unique pairs."""
        self._entries.clear()
        if not self.path.exists():
            return 0
        with self.path.open("r", encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_no} of {self.path}: {exc}"
                    ) from exc
                qid = str(obj["query_id"])
                gid = str(obj["gallery_id"])
                self._entries[(qid, gid)] = obj
        return len(self._entries)

    def get(self, query_id: str, gallery_id: str) -> dict[str, Any] | None:
        """Return cached score dict for ``(query_id, gallery_id)`` or ``None``."""
        return self._entries.get((str(query_id), str(gallery_id)))

    def has(self, query_id: str, gallery_id: str) -> bool:
        """Return whether ``(query_id, gallery_id)`` is present in cache."""
        return (str(query_id), str(gallery_id)) in self._entries

    def __contains__(self, key: tuple[str, str]) -> bool:
        return (str(key[0]), str(key[1])) in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def put(
        self,
        query_id: str | Mapping[str, Any],
        gallery_id: str | None = None,
        *,
        logit: float | None = None,
        prob: float | None = None,
        yes_logit: float | None = None,
        no_logit: float | None = None,
        model_id: str = "",
    ) -> dict[str, Any]:
        """Persist one reranker entry with flushed JSONL append and update memory."""
        if isinstance(query_id, Mapping):
            payload = query_id
            qid = str(payload["query_id"])
            gid = str(payload["gallery_id"])
            logit_val = float(payload["logit"])
            prob_val = (
                float(payload["prob"])
                if payload.get("prob") is not None
                else _sigmoid(logit_val)
            )
            yes_val = (
                float(payload["yes_logit"]) if payload.get("yes_logit") is not None else None
            )
            no_val = float(payload["no_logit"]) if payload.get("no_logit") is not None else None
            model_val = str(payload.get("model_id", model_id))
        else:
            if gallery_id is None or logit is None:
                raise ValueError("gallery_id and logit are required when query_id is a string.")
            qid = str(query_id)
            gid = str(gallery_id)
            logit_val = float(logit)
            prob_val = float(prob) if prob is not None else _sigmoid(logit_val)
            yes_val = float(yes_logit) if yes_logit is not None else None
            no_val = float(no_logit) if no_logit is not None else None
            model_val = str(model_id)

        entry: dict[str, Any] = {
            "query_id": qid,
            "gallery_id": gid,
            "logit": logit_val,
            "prob": prob_val,
            "yes_logit": yes_val,
            "no_logit": no_val,
            "model_id": model_val,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
            handle.flush()

        self._entries[(qid, gid)] = entry
        return entry

    def put_many(self, entries: Sequence[Mapping[str, Any]], model_id: str = "") -> None:
        """Append many ``{query_id, gallery_id, logit, ...}`` entries with one file open."""
        rows = []
        for e in entries:
            logit_val = float(e["logit"])
            row = {
                "query_id": str(e["query_id"]),
                "gallery_id": str(e["gallery_id"]),
                "logit": logit_val,
                "prob": float(e["prob"]) if e.get("prob") is not None else _sigmoid(logit_val),
                "yes_logit": e.get("yes_logit"),
                "no_logit": e.get("no_logit"),
                "model_id": str(e.get("model_id", model_id)),
            }
            if e.get("tok") is not None:  # per-token log-probabilities of the caption scorer
                row["tok"] = e["tok"]
            rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(r) + "\n" for r in rows))
            handle.flush()
        for r in rows:
            self._entries[(r["query_id"], r["gallery_id"])] = r


class QwenVLReranker:
    """Wrapper around ``Qwen/Qwen3-VL-Reranker-2B`` using ``yes``/``no`` logit diff."""

    def __init__(
        self,
        model_id: str = DEFAULT_RERANKER_MODEL_ID,
        dtype: str | torch.dtype = "auto",
        device: str | torch.device | None = None,
        max_side: int = 384,
        instruct: str = DEFAULT_RERANK_INSTRUCT,
        lazy_load: bool = True,
        processor: Any = None,
        backbone: Any = None,
        w_yes: torch.Tensor | None = None,
        w_no: torch.Tensor | None = None,
        upscale: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = _resolve_device(device)
        self.dtype = _resolve_dtype(dtype, self.device)
        self.max_side = max_side
        self.upscale = upscale
        self.instruct = instruct

        self.processor = processor
        self.backbone = backbone
        self.w_yes = w_yes.float().to(self.device) if w_yes is not None else None
        self.w_no = w_no.float().to(self.device) if w_no is not None else None

        if not lazy_load and not self.is_loaded:
            self.load()

    @property
    def is_loaded(self) -> bool:
        return (
            self.processor is not None
            and self.backbone is not None
            and self.w_yes is not None
            and self.w_no is not None
        )

    def load(self) -> None:
        """Load processor and Qwen3-VL backbone, retaining only yes/no head vectors."""
        if self.is_loaded:
            return
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(self.model_id, padding_side="left")
        quant = int8_kwargs(self.device)
        lm, info = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id, dtype=self.dtype, output_loading_info=True, **quant
        )
        if info["missing_keys"]:  # transformers would re-initialise these at random without an error
            raise RuntimeError(f"weights not loaded from {self.model_id}: {list(info['missing_keys'])[:3]} ...")
        lm = (lm if quant else lm.to(self.device)).eval()
        vocab = processor.tokenizer.get_vocab()
        if "yes" not in vocab or "no" not in vocab:
            raise KeyError("Tokenizer vocabulary missing required 'yes'/'no' tokens.")
        tok_yes = vocab["yes"]
        tok_no = vocab["no"]

        lm_head = lm.lm_head if hasattr(lm, "lm_head") else lm.get_output_embeddings()
        self.w_yes = lm_head.weight.data[tok_yes].float().to(self.device).clone()
        self.w_no = lm_head.weight.data[tok_no].float().to(self.device).clone()
        self.backbone = lm.model
        if hasattr(lm, "lm_head"):
            del lm.lm_head
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        self.processor = processor

    def build_messages(self, caption: str, image: Image.Image) -> list[dict[str, Any]]:
        """Build the verified Qwen3-VL-Reranker pointwise chat prompt."""
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<Instruct>: " + self.instruct},
                    {"type": "text", "text": "<Query>:"},
                    {"type": "text", "text": caption},
                    {"type": "text", "text": "\n<Document>:"},
                    {"type": "image", "image": image},
                ],
            },
        ]

    def score_pair(
        self,
        caption: str,
        image_or_path: Image.Image | str | Path | bytes,
    ) -> dict[str, Any]:
        """Score a single ``(caption, image)`` pair returning logit diff and probability."""
        self.load()
        assert self.processor is not None
        assert self.backbone is not None
        assert self.w_yes is not None
        assert self.w_no is not None

        im = resize_for_qwen3(_coerce_rgb_image(image_or_path), max_side=self.max_side, upscale=self.upscale)
        msgs = self.build_messages(caption, im)
        inputs = self.processor.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        if hasattr(inputs, "to"):
            inputs = inputs.to(self.device)

        with torch.no_grad():
            hidden = self.backbone(**inputs).last_hidden_state[:, -1].float()
            yes_logit = float((hidden @ self.w_yes).item())
            no_logit = float((hidden @ self.w_no).item())
            logit = yes_logit - no_logit

        if not math.isfinite(yes_logit):
            yes_logit = 0.0
        if not math.isfinite(no_logit):
            no_logit = 0.0
        if not math.isfinite(logit):
            logit = 0.0
        prob = _sigmoid(logit)
        return {
            "logit": logit,
            "prob": prob,
            "yes_logit": yes_logit,
            "no_logit": no_logit,
            "model_id": self.model_id,
        }

    def score_batch(
        self,
        captions: Sequence[str],
        images: Sequence[Image.Image | str | Path | bytes],
    ) -> list[dict[str, Any]]:
        """Score ``(caption_i, image_i)`` pairs in one left-padded forward pass.

        Equivalent to ``score_pair`` per pair (the last position of a left-padded row is the
        generation-prompt token), but amortises the backbone over the batch.
        """
        if len(captions) != len(images):
            raise ValueError(f"captions ({len(captions)}) and images ({len(images)}) differ in length.")
        if not captions:
            return []
        self.load()
        return self.score_inputs(self.prepare_inputs(captions, images))

    def prepare_inputs(
        self,
        captions: Sequence[str],
        images: Sequence[Image.Image | str | Path | bytes],
    ) -> Any:
        """CPU-side preprocessing for ``score_inputs`` (safe to run in DataLoader workers).

        Needs only the processor, which is loaded on demand without the model.
        """
        if self.processor is None:
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(self.model_id, padding_side="left")
        ims = [resize_for_qwen3(_coerce_rgb_image(im), max_side=self.max_side, upscale=self.upscale) for im in images]
        texts = [
            self.processor.apply_chat_template(
                self.build_messages(cap, im), tokenize=False, add_generation_prompt=True
            )
            for cap, im in zip(captions, ims)
        ]
        return self.processor(text=texts, images=ims, padding=True, return_tensors="pt")

    def score_inputs(self, inputs: Any) -> list[dict[str, Any]]:
        """GPU forward on inputs from ``prepare_inputs``; returns one score dict per row."""
        self.load()
        assert self.backbone is not None and self.w_yes is not None and self.w_no is not None
        if hasattr(inputs, "to"):
            inputs = inputs.to(self.device)
        with torch.no_grad():
            hidden = self.backbone(**inputs).last_hidden_state[:, -1].float()
            yes = (hidden @ self.w_yes).cpu().tolist()
            no = (hidden @ self.w_no).cpu().tolist()

        out: list[dict[str, Any]] = []
        for y, n in zip(yes, no):
            y = y if math.isfinite(y) else 0.0
            n = n if math.isfinite(n) else 0.0
            logit = y - n
            out.append({"logit": logit, "prob": _sigmoid(logit), "yes_logit": y, "no_logit": n,
                        "model_id": self.model_id})
        return out

    def score_query_candidates(
        self,
        caption: str,
        candidate_images: Sequence[Image.Image | str | Path | bytes],
    ) -> list[dict[str, Any]]:
        """Score all candidate images for one query caption in input order."""
        return [self.score_pair(caption, img) for img in candidate_images]


def _lookup_cache_entry(
    cache: RerankScoreCache | Mapping[tuple[str, str], Mapping[str, Any]],
    query_id: str,
    gallery_id: str,
) -> Mapping[str, Any] | None:
    if isinstance(cache, RerankScoreCache):
        return cache.get(query_id, gallery_id)
    return cache.get((query_id, gallery_id))


def apply_rerank_fusion(
    records: Sequence[Mapping[str, Any]],
    cache: RerankScoreCache | Mapping[tuple[str, str], Mapping[str, Any]],
    blend_weight: float = 1.0,
    use_prob: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Populate ``s2_score`` from cache on routed queries and re-sort candidates.

    Uses ``blend_weight * s2_norm + (1 - blend_weight) * s1_norm`` over scored
    candidates per routed query (default ``blend_weight=1.0`` pure reranker per
    Exp 3). Unrouted queries are preserved unmodified.
    """
    if not (0.0 <= blend_weight <= 1.0):
        raise ValueError(f"blend_weight must be in [0, 1], got {blend_weight}.")

    updated = [copy.deepcopy(dict(rec)) for rec in records]
    routed_queries = 0
    unrouted_queries = 0
    routed_queries_with_scores = 0
    top1_flip_count = 0
    cache_hits = 0
    missing_pairs = 0
    score_key = "prob" if use_prob else "logit"

    for rec in updated:
        if not rec.get("routed", False):
            unrouted_queries += 1
            continue

        routed_queries += 1
        cands = rec.get("candidates") or []
        if not cands:
            continue

        qid = str(rec["query_id"])
        old_top1 = str(cands[0]["gallery_id"])
        scored_positions: list[int] = []
        unscored_positions: list[int] = []

        for pos, cand in enumerate(cands):
            gid = str(cand["gallery_id"])
            entry = _lookup_cache_entry(cache, qid, gid)
            if entry is not None and entry.get(score_key) is not None:
                cand["s2_score"] = float(entry[score_key])
                cache_hits += 1
                scored_positions.append(pos)
            else:
                missing_pairs += 1
                unscored_positions.append(pos)

        if not scored_positions:
            continue

        routed_queries_with_scores += 1
        s1_vals = np.array([float(cands[p]["s1_score"]) for p in scored_positions], dtype=np.float64)
        s2_vals = np.array([float(cands[p]["s2_score"]) for p in scored_positions], dtype=np.float64)
        s1_norm = (s1_vals - np.mean(s1_vals)) / (np.std(s1_vals) + 1e-6)
        s2_norm = (s2_vals - np.mean(s2_vals)) / (np.std(s2_vals) + 1e-6)
        blended = blend_weight * s2_norm + (1.0 - blend_weight) * s1_norm

        ordered_scored = sorted(
            range(len(scored_positions)),
            key=lambda i: (
                -float(blended[i]),
                -float(s1_vals[i]),
                scored_positions[i],
            ),
        )
        new_cands = [cands[scored_positions[i]] for i in ordered_scored]
        new_cands.extend(cands[p] for p in unscored_positions)
        rec["candidates"] = new_cands

        new_top1 = str(new_cands[0]["gallery_id"])
        if new_top1 != old_top1:
            top1_flip_count += 1

    total_queries = len(updated)
    stats = {
        "total_queries": total_queries,
        "routed_queries": routed_queries,
        "unrouted_queries": unrouted_queries,
        "routed_queries_with_scores": routed_queries_with_scores,
        "top1_flip_count": top1_flip_count,
        "top1_flip_rate": round(top1_flip_count / routed_queries, 6) if routed_queries > 0 else 0.0,
        "top1_flip_rate_overall": round(top1_flip_count / total_queries, 6) if total_queries > 0 else 0.0,
        "cache_hits": cache_hits,
        "missing_pairs": missing_pairs,
        "blend_weight": float(blend_weight),
        "use_prob": bool(use_prob),
    }
    return updated, stats


def _resolve_caption(
    captions_by_id: Mapping[str, str] | Sequence[str],
    rec: Mapping[str, Any],
) -> str:
    qid = str(rec["query_id"])
    if isinstance(captions_by_id, Mapping):
        if qid in captions_by_id:
            return str(captions_by_id[qid])
        raise KeyError(f"Caption not found for query_id={qid!r}.")
    q_idx = int(rec["query_idx"])
    return str(captions_by_id[q_idx])


def _resolve_image(
    image_resolver: Callable[[str], Any] | Mapping[str, Any],
    gallery_id: str,
) -> Any:
    if isinstance(image_resolver, Mapping):
        if gallery_id in image_resolver:
            return image_resolver[gallery_id]
        raise KeyError(f"Image not found for gallery_id={gallery_id!r}.")
    return image_resolver(gallery_id)


def _call_scorer(scorer: Any, caption: str, image_or_path: Any) -> Mapping[str, Any]:
    if hasattr(scorer, "score_pair") and callable(scorer.score_pair):
        return scorer.score_pair(caption, image_or_path)
    if callable(scorer):
        return scorer(caption, image_or_path)
    raise TypeError(f"Scorer must implement score_pair() or be callable, got {type(scorer).__name__}.")


def rerank_routed_candidates(
    records: Sequence[Mapping[str, Any]],
    captions_by_id: Mapping[str, str] | Sequence[str],
    image_resolver: Callable[[str], Any] | Mapping[str, Any],
    scorer: Any,
    cache_path: str | Path,
    top_k: int = 12,
    blend_weight: float = 1.0,
    *,
    use_prob: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resumable end-to-end driver: score cache misses, flush incrementally, and fuse."""
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    cache = RerankScoreCache(cache_path)
    default_model_id = str(getattr(scorer, "model_id", ""))
    total_routed_pairs = 0
    skipped_cached_pairs = 0
    scored_new_pairs = 0

    for rec in records:
        if not rec.get("routed", False):
            continue
        qid = str(rec["query_id"])
        caption = _resolve_caption(captions_by_id, rec)
        cands = (rec.get("candidates") or [])[:top_k]

        for cand in cands:
            gid = str(cand["gallery_id"])
            total_routed_pairs += 1
            if cache.has(qid, gid):
                skipped_cached_pairs += 1
                continue

            img_or_path = _resolve_image(image_resolver, gid)
            result = _call_scorer(scorer, caption, img_or_path)
            logit_val = float(result["logit"])
            prob_val = (
                float(result["prob"])
                if result.get("prob") is not None
                else _sigmoid(logit_val)
            )
            cache.put(
                qid,
                gid,
                logit=logit_val,
                prob=prob_val,
                yes_logit=result.get("yes_logit"),
                no_logit=result.get("no_logit"),
                model_id=str(result.get("model_id", default_model_id)),
            )
            scored_new_pairs += 1

    updated_records, fusion_stats = apply_rerank_fusion(
        records,
        cache,
        blend_weight=blend_weight,
        use_prob=use_prob,
    )
    stats = {
        **fusion_stats,
        "top_k": top_k,
        "total_routed_pairs": total_routed_pairs,
        "skipped_cached_pairs": skipped_cached_pairs,
        "scored_new_pairs": scored_new_pairs,
        "cache_size": len(cache),
        "cache_path": str(cache.path),
    }
    return updated_records, stats


def load_captions_by_id(query_text_path: str | Path) -> dict[str, str]:
    """Load ``{query_id: caption}`` from JSONL, JSON list, or JSON mapping."""
    path = Path(query_text_path)
    if not path.is_file():
        raise FileNotFoundError(f"Query text file not found: {path}")

    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Query text file is empty: {path}")

    def _extract_pair(obj: Mapping[str, Any]) -> tuple[str, str]:
        qid = obj.get("query_id") or obj.get("query_index") or obj.get("id")
        cap = obj.get("caption") or obj.get("text") or obj.get("query")
        if qid is None or cap is None:
            raise KeyError(f"Query entry missing id/caption fields: {list(obj.keys())}")
        return str(qid).strip(), str(cap)

    if raw_text[0] in "{[":
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, Mapping):
            if any(k in parsed for k in ("query_id", "query_index", "id")) and any(
                k in parsed for k in ("caption", "text", "query")
            ):
                qid, cap = _extract_pair(parsed)
                return {qid: cap}
            return {str(k).strip(): str(v) for k, v in parsed.items()}
        if isinstance(parsed, list):
            return dict(_extract_pair(item) for item in parsed)

    captions: dict[str, str] = {}
    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, Mapping):
            raise ValueError(f"Expected JSON object on line {line_no} of {path}.")
        qid, cap = _extract_pair(obj)
        captions[qid] = cap
    return captions


def _strip_ext_key(name: str) -> str:
    lower = name.lower()
    for ext in IMAGE_EXTENSIONS:
        if lower.endswith(ext):
            return name[: -len(ext)]
    return name


class ZipImageResolver:
    """Resolve gallery IDs from ``gallery.zip`` without unpacking all images."""

    def __init__(
        self,
        gallery_zip_path: str | Path,
        extract_dir: str | Path | None = None,
    ) -> None:
        self.zip_path = Path(gallery_zip_path)
        if not self.zip_path.is_file():
            raise FileNotFoundError(f"gallery.zip not found: {self.zip_path}")
        self.extract_dir = Path(extract_dir) if extract_dir is not None else None
        self._zf = ZipFile(self.zip_path, "r")
        self._index: dict[str, str] = {}
        for member in self._zf.namelist():
            if member.endswith("/") or "__MACOSX" in member:
                continue
            if not member.lower().endswith(IMAGE_EXTENSIONS):
                continue
            clean = member.lstrip("./")
            base = clean.rsplit("/", 1)[-1]
            stem = _strip_ext_key(base)
            self._index.setdefault(member, member)
            self._index.setdefault(clean, member)
            self._index.setdefault(base, member)
            self._index.setdefault(stem, member)

    def __enter__(self) -> ZipImageResolver:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._zf.close()

    def __call__(self, gallery_id: str) -> Image.Image | Path:
        raw = str(gallery_id).strip().replace("\\", "/")
        candidates = (
            raw,
            raw.lstrip("./"),
            raw.rsplit("/", 1)[-1],
            _strip_ext_key(raw.rsplit("/", 1)[-1]),
        )
        member = next((self._index[k] for k in candidates if k in self._index), None)
        if member is None:
            raise FileNotFoundError(
                f"Gallery image {gallery_id!r} not found in {self.zip_path}."
            )

        if self.extract_dir is not None:
            out_path = self.extract_dir / member.lstrip("./")
            if not out_path.exists():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(self._zf.read(member))
            return out_path

        with Image.open(io.BytesIO(self._zf.read(member))) as im:
            return im.convert("RGB")


class DirImageResolver:
    """Resolve gallery IDs from an unpacked image directory."""

    def __init__(self, image_dir: str | Path) -> None:
        self.image_dir = Path(image_dir)
        if not self.image_dir.is_dir():
            raise NotADirectoryError(f"Image directory not found: {self.image_dir}")
        self._index: dict[str, Path] = {}
        for path in self.image_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            rel = path.relative_to(self.image_dir).as_posix()
            self._index.setdefault(rel, path)
            self._index.setdefault(path.name, path)
            self._index.setdefault(path.stem, path)

    def __call__(self, gallery_id: str) -> Path:
        raw = str(gallery_id).strip().replace("\\", "/")
        candidates = (
            raw,
            raw.lstrip("./"),
            raw.rsplit("/", 1)[-1],
            _strip_ext_key(raw.rsplit("/", 1)[-1]),
        )
        found = next((self._index[k] for k in candidates if k in self._index), None)
        if found is None:
            raise FileNotFoundError(
                f"Gallery image {gallery_id!r} not found under {self.image_dir}."
            )
        return found


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Route Stage-1 candidates and run resumable Qwen3-VL-Reranker-2B scoring."
    )
    parser.add_argument("--candidates", type=Path, required=True, help="Input candidates_topK.json.")
    parser.add_argument("--query-text", type=Path, required=True, help="Query text JSON/JSONL file.")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--gallery-zip", type=Path, help="Path to gallery.zip (selective read).")
    src_group.add_argument("--image-dir", type=Path, help="Path to unpacked gallery image directory.")
    parser.add_argument(
        "--extract-dir",
        type=Path,
        default=None,
        help="Optional directory to selectively extract only needed gallery.zip images.",
    )
    parser.add_argument("--cache-jsonl", type=Path, required=True, help="Resumable JSONL score cache.")
    parser.add_argument("--out-candidates", type=Path, required=True, help="Output reranked candidates JSON.")
    parser.add_argument("--out-stats", type=Path, default=None, help="Optional stats JSON output path.")
    parser.add_argument("--model", type=str, default=DEFAULT_RERANKER_MODEL_ID, help="HF reranker model ID.")
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
        help="Model compute dtype.",
    )
    parser.add_argument("--tau-margin", type=float, default=0.35, help="Batch margin quantile threshold.")
    parser.add_argument("--margin-threshold", type=float, default=None, help="Explicit margin cutoff.")
    parser.add_argument("--disagree-threshold", type=float, default=0.4, help="Subspace disagreement cutoff.")
    parser.add_argument("--streaming", action="store_true", help="Use query-independent streaming routing.")
    parser.add_argument("--budget-cap", type=float, default=None, help="Optional hard cap in [0, 1].")
    parser.add_argument("--blend-weight", type=float, default=1.0, help="Stage-2 fusion weight in [0, 1].")
    parser.add_argument("--use-prob", action="store_true", help="Fuse sigmoid probabilities instead of logits.")
    parser.add_argument("--top-k", type=int, default=12, help="Candidates per routed query to rerank.")
    parser.add_argument(
        "--use-existing-routing",
        action="store_true",
        help="Keep existing 'routed' flags in --candidates instead of re-running the router.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    records = json.loads(args.candidates.read_text(encoding="utf-8"))
    captions_by_id = load_captions_by_id(args.query_text)

    if args.use_existing_routing:
        routed_records = records
        route_stats: dict[str, Any] = {"skipped_router": True}
    else:
        routed_records, route_stats = route_candidates(
            records,
            tau_margin=args.tau_margin,
            margin_threshold=args.margin_threshold,
            disagree_threshold=args.disagree_threshold,
            streaming=args.streaming,
            budget_cap=args.budget_cap,
        )

    scorer = QwenVLReranker(model_id=args.model, dtype=args.dtype, lazy_load=True)

    if args.gallery_zip is not None:
        with ZipImageResolver(args.gallery_zip, extract_dir=args.extract_dir) as resolver:
            updated_records, rerank_stats = rerank_routed_candidates(
                routed_records,
                captions_by_id=captions_by_id,
                image_resolver=resolver,
                scorer=scorer,
                cache_path=args.cache_jsonl,
                top_k=args.top_k,
                blend_weight=args.blend_weight,
                use_prob=args.use_prob,
            )
    else:
        resolver = DirImageResolver(args.image_dir)
        updated_records, rerank_stats = rerank_routed_candidates(
            routed_records,
            captions_by_id=captions_by_id,
            image_resolver=resolver,
            scorer=scorer,
            cache_path=args.cache_jsonl,
            top_k=args.top_k,
            blend_weight=args.blend_weight,
            use_prob=args.use_prob,
        )

    args.out_candidates.parent.mkdir(parents=True, exist_ok=True)
    args.out_candidates.write_text(json.dumps(updated_records, indent=2), encoding="utf-8")

    summary = {"routing": route_stats, "rerank": rerank_stats}
    if args.out_stats is not None:
        args.out_stats.parent.mkdir(parents=True, exist_ok=True)
        args.out_stats.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
