"""AI City Challenge 2026 Track 4 submission exporter and validator."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
INVALID_STRING_TOKENS = {"", "nan", "none", "null", "na", "inf", "-inf"}
DEFAULT_CANDIDATE_KEYS = (
    "topk_gallery",
    "candidates",
    "reranked",
    "gallery_ids",
    "top12_paths",
    "top12_paths_64",
    "top10_paths",
    "ranking",
)


def normalize_gallery_id(value: Any) -> str:
    """Normalize a gallery path or filename to its bare submission stem ID."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError(f"Invalid gallery ID value: {value!r}")
    raw = str(value).strip()
    if raw.lower() in INVALID_STRING_TOKENS:
        raise ValueError(f"Invalid gallery ID token: {value!r}")

    name = raw.replace("\\", "/").rsplit("/", 1)[-1].strip()
    lower = name.lower()
    for ext in IMAGE_EXTENSIONS:
        if lower.endswith(ext):
            name = name[: -len(ext)]
            break

    if not name or name.lower() in INVALID_STRING_TOKENS or any(ch.isspace() for ch in name):
        raise ValueError(f"Normalized gallery ID is invalid: {value!r} -> {name!r}")
    return name


def load_query_index(query_index_path: str | Path) -> list[str]:
    """Load ordered query IDs from query_index.txt."""
    path = Path(query_index_path)
    if not path.is_file():
        raise FileNotFoundError(f"query_index.txt not found: {path}")

    queries = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not queries:
        raise ValueError(f"query_index.txt is empty: {path}")
    if len(set(queries)) != len(queries):
        raise ValueError(f"Duplicate query IDs found in {path}")
    return queries


def load_gallery_ids_from_zip(gallery_zip_path: str | Path) -> set[str]:
    """Extract normalized gallery IDs from gallery.zip without unpacking files."""
    path = Path(gallery_zip_path)
    if not path.is_file():
        raise FileNotFoundError(f"gallery.zip not found: {path}")

    ids: set[str] = set()
    with ZipFile(path, "r") as zf:
        for name in zf.namelist():
            if name.endswith("/") or "__MACOSX" in name:
                continue
            if name.lower().endswith(IMAGE_EXTENSIONS):
                ids.add(normalize_gallery_id(name))
    if not ids:
        raise ValueError(f"No valid gallery image entries found in {path}")
    return ids


def _extract_item_id(item: Any) -> str:
    """Extract and normalize a gallery ID from a string or candidate dict."""
    if isinstance(item, Mapping):
        for key in ("gallery_id", "image", "path", "gallery_path", "id"):
            if key in item and item[key] is not None:
                return normalize_gallery_id(item[key])
        raise ValueError(f"Candidate dict missing gallery ID field: {list(item.keys())}")
    return normalize_gallery_id(item)


def _extract_row_candidates(row: Any, candidate_key: str | None = None) -> list[str]:
    """Extract ordered gallery IDs from a ranking row or sequence."""
    if isinstance(row, Mapping):
        if candidate_key is not None:
            if candidate_key not in row:
                raise KeyError(f"Candidate key {candidate_key!r} not in row keys {list(row.keys())}")
            raw_list = row[candidate_key]
        else:
            raw_list = None
            for key in DEFAULT_CANDIDATE_KEYS:
                if key in row and row[key] is not None:
                    raw_list = row[key]
                    break
            if raw_list is None:
                raise KeyError(f"Could not find candidate list in row keys {list(row.keys())}")
    elif isinstance(row, Sequence) and not isinstance(row, (str, bytes)):
        raw_list = row
    else:
        raise TypeError(f"Unsupported ranking row type: {type(row).__name__}")

    return [_extract_item_id(item) for item in raw_list]


def _load_candidates_source(source: Any) -> Any:
    """Load candidates_or_rankings from disk if a path is provided."""
    if not isinstance(source, (str, Path)):
        return source
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Candidates/rankings file not found: {path}")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_rankings_map(
    candidates_or_rankings: Any,
    query_order: list[str],
    candidate_key: str | None = None,
) -> dict[str, list[str]]:
    """Normalize supported candidate/ranking inputs to {query_id: [gallery_id, ...]}."""
    data = _load_candidates_source(candidates_or_rankings)
    rankings: dict[str, list[str]] = {}

    if isinstance(data, Mapping):
        for qid, row in data.items():
            rankings[str(qid).strip()] = _extract_row_candidates(row, candidate_key=candidate_key)
        return rankings

    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        for idx, row in enumerate(data):
            if isinstance(row, Mapping):
                qid_raw = row.get("query_index") or row.get("query_id") or row.get("id")
                if qid_raw is None:
                    if "query_idx" in row:
                        qid = query_order[int(row["query_idx"])]
                    elif len(data) == len(query_order):
                        qid = query_order[idx]
                    else:
                        raise KeyError(f"Row {idx} missing query identifier.")
                else:
                    qid = str(qid_raw).strip()
                rankings[qid] = _extract_row_candidates(row, candidate_key=candidate_key)
            else:
                if len(data) != len(query_order):
                    raise ValueError(
                        f"Positional rankings length {len(data)} != query_index length {len(query_order)}."
                    )
                rankings[query_order[idx]] = _extract_row_candidates(row, candidate_key=candidate_key)
        return rankings

    raise TypeError(f"Unsupported candidates_or_rankings type: {type(data).__name__}")


def _resolve_valid_gallery_set(valid_gallery_ids: Collection[str] | Path | str | None) -> set[str] | None:
    """Normalize valid_gallery_ids from a collection or a gallery.zip path."""
    if valid_gallery_ids is None:
        return None
    if isinstance(valid_gallery_ids, (str, Path)):
        p = Path(valid_gallery_ids)
        if p.suffix.lower() == ".zip":
            return load_gallery_ids_from_zip(p)
        raise ValueError(f"Unsupported valid_gallery_ids path: {p}")
    return {normalize_gallery_id(gid) for gid in valid_gallery_ids}


def export_submission(
    candidates_or_rankings: Any,
    query_index_path: str | Path,
    out_dir: str | Path,
    *,
    topk: int = 10,
    candidate_key: str | None = None,
    valid_gallery_ids: Collection[str] | Path | str | None = None,
) -> tuple[Path, Path]:
    """Export AI City 2026 Track 4 answer.txt and answer.zip.

    Each line of ``answer.txt`` contains ``topk`` (default 10) space-separated
    gallery stem IDs (no ``gallery/`` prefix, no ``.jpg`` suffix), aligned 1-to-1
    with the line order of ``query_index_path``.
    """
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")

    query_order = load_query_index(query_index_path)
    rankings = _normalize_rankings_map(
        candidates_or_rankings, query_order=query_order, candidate_key=candidate_key
    )
    valid_set = _resolve_valid_gallery_set(valid_gallery_ids)

    lines: list[str] = []
    for qid in query_order:
        if qid not in rankings:
            raise KeyError(f"Query {qid!r} missing from candidates_or_rankings.")
        cands = rankings[qid]
        if len(cands) < topk:
            raise ValueError(f"Query {qid!r} has only {len(cands)} candidates (need {topk}).")
        top_ids = cands[:topk]
        if len(set(top_ids)) != topk:
            raise ValueError(f"Query {qid!r} has duplicate gallery IDs in top-{topk}: {top_ids}")
        if valid_set is not None:
            unknown = [gid for gid in top_ids if gid not in valid_set]
            if unknown:
                raise ValueError(f"Query {qid!r} contains unknown gallery IDs: {unknown}")
        lines.append(" ".join(top_ids))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    answer_txt = out_path / "answer.txt"
    answer_zip = out_path / "answer.zip"

    answer_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    answer_zip.unlink(missing_ok=True)
    with ZipFile(answer_zip, "w", compression=ZIP_DEFLATED) as zf:
        zf.write(answer_txt, arcname="answer.txt")

    return answer_txt, answer_zip


def _read_answer_lines(answer_path: Path) -> list[str]:
    """Read lines from answer.txt or answer.zip (validating zip root structure)."""
    if not answer_path.is_file():
        raise FileNotFoundError(f"Submission file not found: {answer_path}")
    if answer_path.suffix.lower() == ".zip":
        with ZipFile(answer_path, "r") as zf:
            names = zf.namelist()
            if "answer.txt" not in names:
                raise ValueError(f"{answer_path} missing 'answer.txt' at archive root (found {names}).")
            text = zf.read("answer.txt").decode("utf-8")
    else:
        text = answer_path.read_text(encoding="utf-8")

    raw_lines = text.splitlines()
    return raw_lines


def validate_submission(
    answer_txt_path: str | Path,
    query_index_path: str | Path,
    valid_gallery_ids: Collection[str] | Path | str | None = None,
    *,
    topk: int = 10,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Validate an answer.txt (or answer.zip) submission against Track 4 rules.

    Checks:
      - Exact line count matching ``query_index_path`` (1,978 for PAB2026) with no blank lines
      - Exactly ``topk`` (10) tokens per line
      - No empty, NaN/None/null, path-prefixed, or extension-suffixed tokens
      - No duplicate gallery IDs within a line
      - All gallery IDs exist in ``valid_gallery_ids`` (when provided)
    """
    query_order = load_query_index(query_index_path)
    valid_set = _resolve_valid_gallery_set(valid_gallery_ids)
    lines = _read_answer_lines(Path(answer_txt_path))

    errors: list[str] = []
    if len(lines) != len(query_order):
        errors.append(f"Line count mismatch: got {len(lines)}, expected {len(query_order)}.")

    top1_ids: list[str] = []
    for line_idx, line in enumerate(lines):
        if not line.strip():
            errors.append(f"Line {line_idx + 1}: blank line.")
            continue
        tokens = line.split(" ")
        if len(tokens) != topk:
            errors.append(f"Line {line_idx + 1}: expected {topk} tokens, got {len(tokens)}.")
        seen_in_line: set[str] = set()
        for tok in tokens:
            if not tok or tok.lower() in INVALID_STRING_TOKENS or any(ch.isspace() for ch in tok):
                errors.append(f"Line {line_idx + 1}: invalid/empty/NaN token {tok!r}.")
                continue
            if "/" in tok or "\\" in tok or tok.lower().endswith(IMAGE_EXTENSIONS):
                errors.append(f"Line {line_idx + 1}: token must be bare stem without path/ext: {tok!r}.")
            if tok in seen_in_line:
                errors.append(f"Line {line_idx + 1}: duplicate gallery ID {tok!r}.")
            seen_in_line.add(tok)
            if valid_set is not None and tok not in valid_set:
                errors.append(f"Line {line_idx + 1}: unknown gallery ID {tok!r}.")
        if tokens:
            top1_ids.append(tokens[0])

    counts = Counter(top1_ids)
    colliding = sum(1 for gid in top1_ids if counts[gid] > 1)
    report: dict[str, Any] = {
        "valid": len(errors) == 0,
        "path": str(answer_txt_path),
        "num_lines": len(lines),
        "expected_lines": len(query_order),
        "topk": topk,
        "unique_top1": len(counts),
        "top1_collision_pct": round(100.0 * colliding / len(top1_ids), 4) if top1_ids else 0.0,
        "error_count": len(errors),
        "errors": errors[:20],
    }
    if errors and raise_on_error:
        preview = "\n".join(errors[:10])
        raise ValueError(f"Submission validation failed with {len(errors)} error(s):\n{preview}")
    return report
