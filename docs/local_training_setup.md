# Local Training Setup (DGX + GPU Box)

This project keeps **annotations in git** and **images local**. The annotation JSON files describe bounding boxes but are not useful without the corresponding image files, which never leave your machines.

## Machine roles

| Machine | Role |
|---------|------|
| **DGX Spark** | Agent host (OpenClaw + Qwen), orchestration, stores finished model artifacts |
| **GPU dev box** | Training data, GPU compute, train/validate/export the mobile classifier |

```
DGX Spark                          GPU dev box
┌─────────────────────┐            ┌──────────────────────────────┐
│ OpenClaw + Qwen     │  SSH       │ tickcheck repo (git pull)    │
│ remote_train.sh ────┼──────────► │ populate_workspace.sh        │
│ fetch_artifacts.sh  │◄───────────┤ train_local.sh               │
│ ~/tickcheck-models/ │   scp      │ /data or repo/data/ images   │
└─────────────────────┘            └──────────────────────────────┘
```

## One-time setup (GPU box)

```bash
git clone https://github.com/in8-solutions/tickcheck.git
cd tickcheck

python -m venv venv
source venv/bin/activate
pip install -r src-mobilnet/requirements.txt

cp config.local.env.example config.local.env
# Edit paths for your NAS / local storage
```

### Populate images

Annotations arrive via `git pull`. Copy images from your local store:

```bash
# Option A: explicit source path
./scripts/populate_workspace.sh /mnt/nas/tickcheck/chunks

# Option B: set TICKCHECK_IMAGE_SOURCE in config.local.env, then:
./scripts/populate_workspace.sh

# Specific chunks only
./scripts/populate_workspace.sh /mnt/nas/tickcheck/chunks --chunks 1 2 3
```

This wraps the existing `src/import_images.py` script. It copies `*.jpg` / `*.jpeg` / `*.png` into `data/chunk_*/images/` alongside the git-tracked `annotations.json` files.

Verify readiness:

```bash
python scripts/verify_training_data.py
```

## Training (GPU box)

```bash
source config.local.env   # optional; sets TICKCHECK_DATA_DIR etc.
./scripts/train_local.sh

# Smoke test
./scripts/train_local.sh --quick-test
```

Environment variables (see `config.local.env.example`):

| Variable | Default | Purpose |
|----------|---------|---------|
| `TICKCHECK_DATA_DIR` | `./data` | Chunk annotations + populated images |
| `TICKCHECK_OUTPUT_DIR` | `./outputs/mobile` | Checkpoints, curves, eval results |
| `TICKCHECK_IMAGE_SOURCE` | — | NAS path for `populate_workspace.sh` |

Outputs stay local and gitignored.

## Remote control (DGX → GPU box)

On DGX, configure SSH access to the GPU box:

```bash
cp config.local.env.example config.local.env
# Set TICKCHECK_GPU_HOST, TICKCHECK_GPU_REPO
```

Launch training remotely (runs in tmux on GPU box):

```bash
./scripts/remote_train.sh

# Monitor
ssh -t gpu-box.local tmux attach -t tickcheck-train
```

After training, pull artifacts to DGX:

```bash
./scripts/fetch_artifacts.sh
# Saves best_f1_model.pth, tick_detector.onnx → ~/tickcheck-models/
```

## Evaluation and export (GPU box)

```bash
cd src-mobilnet
source ../config.local.env

python evaluate_mobile.py \
  --model "$TICKCHECK_OUTPUT_DIR/checkpoints/best_f1_model.pth" \
  --input /path/to/test_images \
  --output "$TICKCHECK_OUTPUT_DIR/evaluation"

python evaluate_windowed_mobile.py \
  --model "$TICKCHECK_OUTPUT_DIR/checkpoints/best_f1_model.pth" \
  --input /path/to/test_images \
  --output "$TICKCHECK_OUTPUT_DIR/windowed_eval"

python export_mobile.py \
  --model "$TICKCHECK_OUTPUT_DIR/checkpoints/best_f1_model.pth"
```

## What stays on GitHub

- Source code, configs, docs
- `data/chunk_*/annotations.json` (public, benign without images)
- `data/chunk_*/images/README.md` placeholders

## What stays local

- `data/chunk_*/images/*.jpg` (and other image formats)
- `outputs/`, checkpoints, logs
- `config.local.env`
- `artifacts/` on DGX

## OpenClaw agent on DGX

Typical agent loop:

1. `git pull` on GPU box (or DGX for code-only tasks)
2. `./scripts/populate_workspace.sh` if new chunks added
3. `./scripts/remote_train.sh` from DGX
4. Tail tmux / parse log for metrics
5. `./scripts/fetch_artifacts.sh` when training completes

The agent does not need image data on DGX — only SSH access to the GPU box where data and compute live.

## Merge note

Retrain after merging [PR #4](https://github.com/in8-solutions/tickcheck/pull/4) (P0 pipeline fixes). Existing checkpoints were trained with broken weight init and imbalanced multi-tick negatives.
