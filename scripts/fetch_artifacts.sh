#!/usr/bin/env bash
# Copy trained model artifacts from the GPU box to the DGX.
#
# Usage (from DGX):
#   ./scripts/fetch_artifacts.sh
#   ./scripts/fetch_artifacts.sh --checkpoint best_f1_model.pth

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -f "$REPO_ROOT/config.local.env" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/config.local.env"
fi

GPU_HOST="${TICKCHECK_GPU_HOST:?Set TICKCHECK_GPU_HOST}"
GPU_REPO="${TICKCHECK_GPU_REPO:-~/tickcheck}"
GPU_OUTPUT="${TICKCHECK_OUTPUT_DIR:-${GPU_REPO}/outputs/mobile}"
LOCAL_DEST="${TICKCHECK_DGX_ARTIFACT_DIR:-$REPO_ROOT/artifacts}"
CHECKPOINT="${1:-best_f1_model.pth}"

REMOTE_EXPORT="${GPU_OUTPUT}/export"
REMOTE_CHECKPOINTS="${GPU_OUTPUT}/checkpoints"

mkdir -p "$LOCAL_DEST"

echo "Fetching artifacts from ${GPU_HOST}"
echo "  Remote: ${GPU_OUTPUT}"
echo "  Local:  ${LOCAL_DEST}"
echo

scp "${GPU_HOST}:${REMOTE_CHECKPOINTS}/${CHECKPOINT}" "${LOCAL_DEST}/"
scp "${GPU_HOST}:${REMOTE_EXPORT}/tick_detector.onnx" "${LOCAL_DEST}/" 2>/dev/null || \
  echo "  (ONNX not found — run export_mobile.py on GPU box first)"
scp "${GPU_HOST}:${REMOTE_EXPORT}/model_metadata.json" "${LOCAL_DEST}/" 2>/dev/null || true
scp "${GPU_HOST}:${REMOTE_EXPORT}/ANDROID_DEPLOYMENT.md" "${LOCAL_DEST}/" 2>/dev/null || true

echo
echo "Artifacts saved to ${LOCAL_DEST}:"
ls -lh "$LOCAL_DEST"
