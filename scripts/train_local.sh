#!/usr/bin/env bash
# Run mobile classifier training on the local GPU box.
#
# Usage:
#   ./scripts/train_local.sh              # full training
#   ./scripts/train_local.sh --quick-test # smoke test

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "$REPO_ROOT/config.local.env" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/config.local.env"
fi

export TICKCHECK_DATA_DIR="${TICKCHECK_DATA_DIR:-$REPO_ROOT/data}"
export TICKCHECK_OUTPUT_DIR="${TICKCHECK_OUTPUT_DIR:-$REPO_ROOT/outputs/mobile}"

if [[ -d "$REPO_ROOT/venv" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/venv/bin/activate"
fi

echo "Training mobile tick classifier"
echo "  Data:    $TICKCHECK_DATA_DIR"
echo "  Output:  $TICKCHECK_OUTPUT_DIR"
echo

python "$REPO_ROOT/scripts/verify_training_data.py" --data-dir "$TICKCHECK_DATA_DIR"

LOG_DIR="${TICKCHECK_OUTPUT_DIR}/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"

echo "Logging to $LOG_FILE"
echo

cd "$REPO_ROOT/src-mobilnet"
python train_mobile.py "$@" 2>&1 | tee "$LOG_FILE"

echo
echo "Training complete. Checkpoints: $TICKCHECK_OUTPUT_DIR/checkpoints"
