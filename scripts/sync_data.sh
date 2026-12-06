#!/usr/bin/env bash
set -euo pipefail

MODE="drive-copy"
SRC="/content/drive/MyDrive/05_SharedResources/AICityChallengeTrack4"
DST="/content/data/AICityChallengeTrack4"
FILE_ID=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --src) SRC="$2"; shift 2 ;;
    --dst) DST="$2"; shift 2 ;;
    --file-id) FILE_ID="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$DST"

if [[ "$MODE" == "drive-copy" ]]; then
  if [[ ! -d "$SRC" ]]; then
    echo "Drive source not found: $SRC (mount Google Drive first)" >&2
    exit 1
  fi
  echo "Syncing from $SRC to $DST (local NVMe)..."
  rsync -ah --info=progress2 "$SRC/" "$DST/"
elif [[ "$MODE" == "gdown" ]]; then
  if [[ -z "$FILE_ID" ]]; then
    echo "--file-id is required for --mode gdown" >&2
    exit 1
  fi
  echo "Downloading Google Drive file $FILE_ID to $DST..."
  gdown --id "$FILE_ID" -O "$DST/dataset.zip"
else
  echo "Unsupported mode: $MODE (use drive-copy or gdown)" >&2
  exit 1
fi
