#!/usr/bin/env bash
# Populate the runtime workspace with live training images.
#
# Annotations (annotations.json) ship with the git repo and are harmless without
# the corresponding images. This script copies images from your local/NAS store
# into the workspace expected by the training pipeline.
#
# Usage:
#   ./scripts/populate_workspace.sh /path/to/chunk/source
#   ./scripts/populate_workspace.sh /path/to/chunk/source --chunks 1 2 3
#
# Or set TICKCHECK_IMAGE_SOURCE in config.local.env and run without arguments:
#   source config.local.env
#   ./scripts/populate_workspace.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "$REPO_ROOT/config.local.env" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/config.local.env"
fi

IMAGE_SOURCE="${1:-${TICKCHECK_IMAGE_SOURCE:-}}"
if [[ -z "$IMAGE_SOURCE" ]]; then
  echo "Usage: $0 /path/to/chunk/source [--chunks N ...]" >&2
  echo "  or set TICKCHECK_IMAGE_SOURCE in config.local.env" >&2
  exit 1
fi

if [[ ! -d "$IMAGE_SOURCE" ]]; then
  echo "Image source not found: $IMAGE_SOURCE" >&2
  exit 1
fi

TARGET_DIR="${TICKCHECK_DATA_DIR:-$REPO_ROOT/data}"
shift || true

echo "Populating training workspace"
echo "  Source:  $IMAGE_SOURCE"
echo "  Target:  $TARGET_DIR"
echo "  Note:    annotations.json files come from git; only images are copied"
echo

python "$REPO_ROOT/src/import_images.py" "$IMAGE_SOURCE" --target-dir "$TARGET_DIR" "$@"

echo
echo "Verifying populated chunks..."
python "$REPO_ROOT/scripts/verify_training_data.py" --data-dir "$TARGET_DIR"
