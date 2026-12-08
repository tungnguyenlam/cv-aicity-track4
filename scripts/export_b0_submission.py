#!/usr/bin/env python3
"""Export and validate the B0 frozen SigLIP2 baseline submission for PAB2026."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.submission import (  # noqa: E402
    export_submission,
    load_gallery_ids_from_zip,
    validate_submission,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates",
        type=Path,
        default=PROJECT_ROOT / "runs/exp2_siglip2_audit/real_test_top12_candidates.json",
        help="Path to B0 Top-12 candidates JSON.",
    )
    parser.add_argument(
        "--query-index",
        type=Path,
        default=PROJECT_ROOT / "data/audit/query_index.txt",
        help="Path to PAB2026 query_index.txt.",
    )
    parser.add_argument(
        "--gallery-zip",
        type=Path,
        default=PROJECT_ROOT / "data/audit/gallery.zip",
        help="Path to PAB2026 gallery.zip for ID validation (read without extracting).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "runs/b0_frozen_siglip2",
        help="Output directory for answer.txt and answer.zip.",
    )
    parser.add_argument(
        "--candidate-key",
        type=str,
        default="top12_paths_64",
        help="Field inside each candidate record holding the ordered gallery paths.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    valid_gallery_ids = load_gallery_ids_from_zip(args.gallery_zip)
    answer_txt, answer_zip = export_submission(
        candidates_or_rankings=args.candidates,
        query_index_path=args.query_index,
        out_dir=args.out_dir,
        topk=10,
        candidate_key=args.candidate_key,
        valid_gallery_ids=valid_gallery_ids,
    )
    txt_report = validate_submission(answer_txt, args.query_index, valid_gallery_ids=valid_gallery_ids)
    zip_report = validate_submission(answer_zip, args.query_index, valid_gallery_ids=valid_gallery_ids)
    print(
        json.dumps(
            {
                "gallery_count": len(valid_gallery_ids),
                "answer_txt": txt_report,
                "answer_zip": zip_report,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
