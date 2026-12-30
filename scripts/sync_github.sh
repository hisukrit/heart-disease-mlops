#!/usr/bin/env bash
# Copy local MLOpd → hisukrit/heart-disease-mlops clone (.sync_heart).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_URL="https://github.com/hisukrit/heart-disease-mlops.git"
DEST="${ROOT}/.sync_heart"

if [[ ! -d "${DEST}/.git" ]]; then
  echo "Cloning ${REPO_URL} into ${DEST} ..."
  git clone "$REPO_URL" "$DEST"
fi

mkdir -p "$DEST"
rsync -a --delete \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude 'venv/' \
  --exclude '.sync_heart/' \
  --exclude '.sync_remote/' \
  --exclude 'mlruns/' \
  --exclude 'mlflow.db' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '__pycache__/' \
  --exclude '.DS_Store' \
  --exclude 'MLOps.zip' \
  --exclude '.ipynb_checkpoints/' \
  --exclude 'ci-for-repo-root.yml' \
  "$ROOT/" "$DEST/"

rm -rf "$DEST/raw" "$DEST/processed" "$DEST/processed.cleveland.data" 2>/dev/null || true
rm -f "$DEST/mlflow.db" 2>/dev/null || true

echo "Synced to ${DEST}"
echo "Next:"
echo "  cd ${DEST} && git add -A && git status && git commit -m '...' && git push origin main"