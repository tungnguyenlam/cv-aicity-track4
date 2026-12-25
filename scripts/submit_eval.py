"""Submit an ``answer.zip`` to the AI City 2026 eval server (Track 4, General leaderboard).

Mirrors the web form: login -> TUS upload (``/submission/upload/4``) -> ``/submission/finalize/4``.
Credentials come from the environment (``AICITY_EVAL_USER`` / ``AICITY_EVAL_PASS``), e.g.:

    set -a; . ~/.config/aicity-track4/eval_server.env; set +a
    python scripts/submit_eval.py runs/sub_m2_b1/answer.zip --name M2_WiSE_b1
    python scripts/submit_eval.py --scores 5      # latest results + quota (no submission)

Each call uses one submission from the daily / total quota.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from pathlib import Path

import requests

BASE = "https://eval.aicitychallenge.org/aicity2026"
TRACK = "4"


def login() -> tuple[requests.Session, dict[str, str]]:
    user, pw = os.environ["AICITY_EVAL_USER"], os.environ["AICITY_EVAL_PASS"]
    s = requests.Session()
    s.get(f"{BASE}/login", timeout=30)
    r = s.post(f"{BASE}/login", data={"username": user, "password": pw}, timeout=30)
    if not r.url.rstrip("/").endswith("/submission"):
        sys.exit("login failed")
    page = s.get(f"{BASE}/submission/add/{TRACK}", timeout=30).text
    team_id = re.search(r"teamId:\s*'([^']+)'", page).group(1)
    team_name = re.search(r"teamName:\s*'([^']+)'", page).group(1)
    return s, {"teamId": team_id, "username": user, "teamName": team_name}


def tus_upload(s: requests.Session, path: Path, meta: dict[str, str]) -> str:
    data = path.read_bytes()
    enc = ",".join(f"{k} {base64.b64encode(v.encode()).decode()}" for k, v in meta.items())
    r = s.post(
        f"{BASE}/submission/upload/{TRACK}",
        headers={"Tus-Resumable": "1.0.0", "Upload-Length": str(len(data)), "Upload-Metadata": enc},
        timeout=60,
    )
    r.raise_for_status()
    loc = r.headers["Location"]
    url = loc if loc.startswith("http") else "https://eval.aicitychallenge.org" + loc
    r = s.patch(
        url,
        data=data,
        headers={"Tus-Resumable": "1.0.0", "Upload-Offset": "0", "Content-Type": "application/offset+octet-stream"},
        timeout=300,
    )
    r.raise_for_status()
    if int(r.headers.get("Upload-Offset", -1)) != len(data):
        sys.exit(f"upload incomplete: offset {r.headers.get('Upload-Offset')} != {len(data)}")
    return url.rstrip("/").split("/")[-1]


def show_scores(limit: int) -> None:
    """Print the team's latest Track-4 submissions (name, status, full/half scores) and the quota counters."""
    s, _ = login()
    data = s.get(f"{BASE}/submission/data/{TRACK}", timeout=60).json()
    rows = data if isinstance(data, list) else data.get("rows", data.get("data", []))
    for r in rows[:limit]:
        sc = r.get("scores") or {}
        print(json.dumps({"name": r.get("submissionName"), "submittedOn": r.get("submittedOn"),
                          "status": r.get("statusMessage"), **{k: round(v, 2) for k, v in sc.items()}}))
    print(s.get(f"{BASE}/submission/count/{TRACK}", timeout=60).text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", type=Path, nargs="?")
    p.add_argument("--name", help="<=15 chars, [A-Za-z0-9_*@# -]")
    p.add_argument("--scores", type=int, metavar="N", help="only list the latest N submissions with scores")
    args = p.parse_args()
    if args.scores:
        return show_scores(args.scores)
    if args.file is None or args.name is None:
        sys.exit("file and --name are required to submit")
    if not re.fullmatch(r"[\w_*@# -]{1,15}", args.name):
        sys.exit("invalid --name")

    s, team = login()
    mimetype = "application/zip" if args.file.suffix == ".zip" else "text/plain"
    meta = {
        "filename": args.file.name, "trackId": TRACK, "name": args.name, "public": "false", "baseline": "false",
        **team, "mimetype": mimetype, "fileTitle": "Results File", "fileInputName": "resultsFile",
    }
    tus_id = tus_upload(s, args.file, meta)
    r = s.post(
        f"{BASE}/submission/finalize/{TRACK}",
        json={"files": [{"title": "Results File", "filename": args.file.name, "tusId": tus_id}],
              "name": args.name, "public": "false", "baseline": False, **team},
        timeout=120,
    )
    print(json.dumps({"finalize_status": r.status_code, "body": r.text[:300].replace(team["username"], "<user>")}))
    r.raise_for_status()


if __name__ == "__main__":
    main()
