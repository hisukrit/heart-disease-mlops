#!/usr/bin/env bash
# Deprecated: use ./scripts/sync_github.sh (heart-disease-mlops) instead.
# Copy local MLOpd project → BITS_Sem3-Assignment/MLOps_1 clone (sibling .sync_remote).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${ROOT}/.sync_remote/MLOps_1"

if [[ ! -d "${ROOT}/.sync_remote/.git" ]]; then
  echo "Missing ${ROOT}/.sync_remote — run: git clone https://github.com/hisukrit/BITS_Sem3-Assignment.git ${ROOT}/.sync_remote"
  exit 1
fi

mkdir -p "$DEST"
rsync -a --delete \
  --exclude '.venv/' \
  --exclude 'venv/' \
  --exclude '.sync_remote/' \
  --exclude 'mlruns/' \
  --exclude 'mlflow.db' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '__pycache__/' \
  --exclude '.DS_Store' \
  --exclude 'MLOps.zip' \
  --exclude 'ci-for-repo-root.yml' \
  --exclude '.ipynb_checkpoints/' \
  "$ROOT/" "$DEST/"

# Remove mistaken paths that should not live in MLOps_1 root (use data/ instead)
rm -rf "$DEST/raw" "$DEST/processed" "$DEST/processed.cleveland.data" 2>/dev/null || true
rm -f "$DEST/mlflow.db" 2>/dev/null || true

echo "Synced to $DEST"
echo "Next:"
echo "  cd ${ROOT}/.sync_remote && git add MLOps_1 && git status && git commit -m '...' && git push"