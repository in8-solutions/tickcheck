#!/usr/bin/env bash
# Launch training on the GPU dev box from the DGX (agent control plane).
#
# Prerequisites:
#   - Passwordless SSH from DGX to GPU box
#   - tickcheck repo cloned on GPU box with config.local.env
#   - Images populated via populate_workspace.sh on GPU box
#
# Usage (from DGX):
#   export TICKCHECK_GPU_HOST=gpu-box.local
#   ./scripts/remote_train.sh
#   ./scripts/remote_train.sh --quick-test

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -f "$REPO_ROOT/config.local.env" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/config.local.env"
fi

GPU_HOST="${TICKCHECK_GPU_HOST:?Set TICKCHECK_GPU_HOST (e.g. gpu-box.local)}"
GPU_REPO="${TICKCHECK_GPU_REPO:-~/tickcheck}"
SESSION="${TICKCHECK_TRAIN_SESSION:-tickcheck-train}"
EXTRA_ARGS="${*:-}"

REMOTE_CMD="cd ${GPU_REPO} && ./scripts/train_local.sh ${EXTRA_ARGS}"

echo "Launching training on ${GPU_HOST}"
echo "  Repo:    ${GPU_REPO}"
echo "  Session: ${SESSION}"
echo "  Command: ${REMOTE_CMD}"
echo

# Use tmux on the GPU box so training survives SSH disconnect
ssh -t "$GPU_HOST" "tmux has-session -t ${SESSION} 2>/dev/null && \
  echo 'Session ${SESSION} already running. Attach with: ssh -t ${GPU_HOST} tmux attach -t ${SESSION}' && exit 1 || \
  tmux new-session -d -s ${SESSION} bash -lc $(printf '%q' "$REMOTE_CMD")"

echo "Training started in tmux session '${SESSION}' on ${GPU_HOST}"
echo
echo "Monitor:"
echo "  ssh -t ${GPU_HOST} tmux attach -t ${SESSION}"
echo
echo "Fetch best checkpoint to DGX after training:"
echo "  ./scripts/fetch_artifacts.sh"
