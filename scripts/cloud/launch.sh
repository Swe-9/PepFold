#!/usr/bin/env bash
# MiniFold cloud training: run this ON a fresh Linux GPU VM (Ubuntu 22.04, NVIDIA driver + CUDA 12).
# Tested path: 1 node x 8 GPUs (A100 80GB or H100). Works with fewer GPUs (set NGPU).
#
#   git/scp the PepFold folder to the VM, then:
#     bash scripts/cloud/launch.sh            # full pipeline
#     STAGE=data bash scripts/cloud/launch.sh # data only
#     STAGE=train bash scripts/cloud/launch.sh
#
# Data: OpenProteinSet public bucket (no AWS account needed). Put DATA on a local NVMe disk
# with >= 1.5 TB free; the full training set (~500k chains, MSAs capped at 1024 rows) is ~0.6-1 TB.
set -euo pipefail

DATA=${DATA:-/data/ops}
RUN=${RUN:-/data/runs/af2}
PRESET=${PRESET:-af2}          # af2 (~90M params, AlphaFold 2 widths) or base (~12M)
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
STEPS=${STEPS:-80000}
WORKERS=${WORKERS:-96}
STAGE=${STAGE:-all}
LIMIT=${LIMIT:-0}               # e.g. LIMIT=50000 for a cheaper first pass

cd "$(dirname "$0")/../.."

if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cu124
  .venv/bin/pip install -q numpy gemmi requests tmtools pytest
fi
.venv/bin/python -m pytest -q tests

if [ "$STAGE" = all ] || [ "$STAGE" = data ]; then
  mkdir -p "$DATA"
  .venv/bin/python -u scripts/cloud/prepare_openproteinset.py --out "$DATA" --workers "$WORKERS" \
      --one-per-sequence --limit "$LIMIT" 2>&1 | tee -a "$DATA/prepare.log"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = train ]; then
  mkdir -p "$RUN"
  .venv/bin/torchrun --standalone --nproc_per_node="$NGPU" scripts/cloud/train_ddp.py \
      --data "$DATA" --preset "$PRESET" --out "$RUN" --steps "$STEPS" \
      --crop 256 --max-msa 128 --max-recycle 3 --val-every 2000 2>&1 | tee -a "$RUN/train.log"
fi

echo "Done. Copy $RUN/best.pt back to the Mac as PepFold/runs/cloud/best.pt and start the server with"
echo "  .venv/bin/python web/server.py --ckpt runs/cloud/best.pt"
