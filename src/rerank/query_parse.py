"""Split a person-retrieval query into appearance / action / scene phrases with Qwen3-VL-2B-Instruct (text only).

The parse feeds aspect-specific reranker prompts (``src/rerank/aspect.py``). A failed or empty parse never
blocks the pipeline: a missing aspect falls back to the full caption, and the row is flagged ``ok=False``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

DEFAULT_INSTRUCT_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
ASPECTS = ("appearance", "action", "scene")

PARSE_SYSTEM = (
    "You split a description of a person into three parts. "
    "Reply with one JSON object whose three values are plain strings, and nothing else."
)
PARSE_TEMPLATE = (
    "Split the description into:\n"
    "appearance: only who each person is and what they wear or carry (gender, age, hair, clothing, colors, "
    "carried objects). Never put a pose, a movement or a place in appearance.\n"
    "action: what each person is doing, their pose, or what happens to them (standing, sitting, lying on the "
    "floor, walking, pushing, falling, fighting).\n"
    "scene: where it happens, and the other objects, vehicles and rooms.\n"
    "Copy the exact words of the description. Do not add, guess or summarize anything. "
    'Use "" when a part is missing.\n\n'
    "Description: The image shows a hallway with a gray carpet. A man in a red coat and grey scarf is lying on "
    "the floor, while a woman in a black dress is bending over him.\n"
    'JSON: {{"appearance": "a man in a red coat and grey scarf; a woman in a black dress", '
    '"action": "the man is lying on the floor, the woman is bending over him", '
    '"scene": "a hallway with a gray carpet"}}\n\n'
    "Description: {caption}\n"
    "JSON:"
)
# Values the model writes for a missing attribute instead of an empty string
PLACEHOLDERS = {"", "none", "n/a", "na", "unknown", "not specified", "not mentioned", "not described",
                "not visible", "not applicable", "no visible accessories"}


def load_qwen3_vl(
    model_id: str = DEFAULT_INSTRUCT_MODEL_ID,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Any, Any]:
    """Load a Qwen3-VL conditional-generation model and its processor (left padding, for batching)."""
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_id, padding_side="left")
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return model, processor


def chat_inputs(processor: Any, conversations: Sequence[Any], device: str | None = None) -> Any:
    """Tokenize a batch of chat conversations with left padding (works with transformers 4.57 and 5.x).

    ``device`` (e.g. ``"cuda"``) runs the fast image processor there; the output is identical, only faster.
    Never pass it from DataLoader worker processes.
    """
    import inspect

    kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True, "return_dict": True,
                              "return_tensors": "pt"}
    extra = {"device": device} if device else {}
    if "processor_kwargs" in inspect.signature(processor.apply_chat_template).parameters:
        kwargs["processor_kwargs"] = {"padding": True, **extra}
    else:
        kwargs["padding"] = True
        kwargs.update(extra)
    return processor.apply_chat_template(list(conversations), **kwargs)


def _flatten_value(value: Any) -> str:
    """A nested dict / list answer becomes a comma-joined string without placeholder entries."""
    if isinstance(value, dict):
        parts = [_flatten_value(v) for v in value.values()]
    elif isinstance(value, list):
        parts = [_flatten_value(v) for v in value]
    else:
        text = str(value or "").strip()
        return "" if text.lower().strip(" .") in PLACEHOLDERS else text
    return ", ".join(p for p in parts if p)


def parse_json_response(text: str) -> dict[str, str] | None:
    """Extract the first JSON object from a model reply; ``None`` if there is none or it is invalid."""
    cleaned = re.sub(r"```(?:json)?", "", text)
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    for end in range(start, len(cleaned)):
        if cleaned[end] == "{":
            depth += 1
        elif cleaned[end] == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(cleaned[start : end + 1])
                except json.JSONDecodeError:
                    return None
                if not isinstance(obj, dict):
                    return None
                return {a: _flatten_value(obj.get(a)) for a in ASPECTS}
    return None


def normalize_parse(obj: dict[str, str] | None, caption: str) -> dict[str, Any]:
    """Fill a parse row; appearance and action fall back to the full caption when missing."""
    obj = obj or {}
    app = obj.get("appearance", "").strip()
    act = obj.get("action", "").strip()
    return {
        "appearance": app or caption,
        "action": act or caption,
        "scene": obj.get("scene", "").strip(),
        "ok": bool(app and act),
    }


class ParseCache:
    """Resumable JSONL cache of query parses keyed by ``query_id``."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.rows: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[str(row["query_id"])] = row

    def __contains__(self, query_id: str) -> bool:
        return str(query_id) in self.rows

    def __len__(self) -> int:
        return len(self.rows)

    def get(self, query_id: str) -> dict[str, Any] | None:
        return self.rows.get(str(query_id))

    def put_many(self, rows: Sequence[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                self.rows[str(row["query_id"])] = row
            fh.flush()


class QueryParser:
    """Batched greedy JSON generation with a Qwen3-VL instruct model (no images)."""

    def __init__(self, model: Any, processor: Any, max_new_tokens: int = 160) -> None:
        self.model = model
        self.processor = processor
        self.max_new_tokens = max_new_tokens

    def build_messages(self, caption: str) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": [{"type": "text", "text": PARSE_SYSTEM}]},
            {"role": "user", "content": [{"type": "text", "text": PARSE_TEMPLATE.format(caption=caption)}]},
        ]

    @torch.no_grad()
    def generate(self, captions: Sequence[str]) -> list[str]:
        """Return the raw model reply for each caption."""
        inputs = chat_inputs(self.processor, [self.build_messages(c) for c in captions]).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(new, skip_special_tokens=True)

    def parse(self, captions: Sequence[str]) -> list[dict[str, Any]]:
        return [
            {**normalize_parse(parse_json_response(raw), cap), "raw": raw}
            for cap, raw in zip(captions, self.generate(captions))
        ]


def run_parse(
    parser: QueryParser,
    items: Sequence[tuple[str, str]],
    cache: ParseCache,
    batch_size: int = 32,
    log_every: int = 10,
) -> dict[str, int]:
    """Parse every ``(query_id, caption)`` not yet in ``cache``; returns counts."""
    todo = [(str(q), c) for q, c in items if str(q) not in cache]
    for b, start in enumerate(range(0, len(todo), batch_size)):
        chunk = todo[start : start + batch_size]
        parsed = parser.parse([c for _, c in chunk])
        cache.put_many([{"query_id": q, "caption": c, **p} for (q, c), p in zip(chunk, parsed)])
        if b % log_every == 0:
            print(f"[parse] {min(start + batch_size, len(todo))}/{len(todo)}", flush=True)
    rows = [cache.get(str(q)) for q, _ in items]
    return {"total": len(items), "new": len(todo), "ok": sum(bool(r and r["ok"]) for r in rows)}
