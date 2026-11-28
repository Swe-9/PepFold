#!/usr/bin/env bash
# Upload MiniFold to Kaggle and start a free GPU training session.
#
# One-time setup (free):
#   1. Create a Kaggle account and verify your phone (Settings -> Phone verification);
#      this is required for GPU and internet in notebooks.
#   2. Settings -> API -> "Create New Token" downloads kaggle.json.
#      mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
#
# Then, from the PepFold folder:
#   bash scripts/kaggle/push_kaggle.sh            # first session
#   bash scripts/kaggle/push_kaggle.sh            # every later session (continues training)
#   bash scripts/kaggle/push_kaggle.sh status     # check progress
#   bash scripts/kaggle/push_kaggle.sh fetch      # download best.pt into runs/kaggle/
set -euo pipefail
cd "$(dirname "$0")/../.."
KAGGLE=${KAGGLE:-.venv/bin/kaggle}
USER_NAME=${KAGGLE_USERNAME:-$($KAGGLE config view 2>/dev/null | sed -n "s/^- username: //p")}
[ -n "$USER_NAME" ] || { echo "Kaggle credentials not found (~/.kaggle/access_token or kaggle.json)"; exit 1; }
CODE_DS="$USER_NAME/minifold-code"
TRAIN_DS="$USER_NAME/minifold-train"
KERNEL="$USER_NAME/minifold-train-kernel"
STAGE=$(mktemp -d)

case "${1:-push}" in
status)
  $KAGGLE kernels status "$KERNEL"; exit 0 ;;
fetch)
  mkdir -p runs/kaggle
  $KAGGLE kernels output "$KERNEL" -p runs/kaggle/out --file-pattern 'run/(best|last)\.pt|run/log\.jsonl|run/val_ids\.json' || \
    $KAGGLE kernels output "$KERNEL" -p runs/kaggle/out
  cp runs/kaggle/out/run/best.pt runs/kaggle/best.pt && echo "saved runs/kaggle/best.pt"; exit 0 ;;
esac

# ---- 1. code dataset (small: python sources + tests only)
mkdir -p "$STAGE/code"
rsync -a --exclude /data --exclude /runs --exclude /web --exclude /.venv --exclude '*.log' --exclude '__pycache__' --exclude .pytest_cache \
      ./ "$STAGE/code/"
cat > "$STAGE/code/dataset-metadata.json" <<EOF
{"title": "minifold-code", "id": "$CODE_DS", "licenses": [{"name": "CC0-1.0"}]}
EOF
if $KAGGLE datasets status "$CODE_DS" >/dev/null 2>&1; then
  $KAGGLE datasets version -p "$STAGE/code" -m "update $(date +%F_%H%M)" -r zip -q
else
  $KAGGLE datasets create -p "$STAGE/code" -r zip -q
fi

# ---- 2. previous session output: attach this kernel's own last output as an input of the next run
#      (kernel_sources). Nothing is downloaded to this machine. Older sessions used a "minifold-train" dataset.
SOURCES="\"$CODE_DS\""
KSOURCES=""
if $KAGGLE kernels status "$KERNEL" 2>/dev/null | grep -q "COMPLETE"; then
  KSOURCES="\"$KERNEL\""
  echo "previous session output will be attached directly (training resumes)"
fi

# ---- 3. kernel (GPU T4 x2, internet on), pushed and started
mkdir -p "$STAGE/kernel"
cp scripts/kaggle/minifold_kaggle.py "$STAGE/kernel/"
cat > "$STAGE/kernel/kernel-metadata.json" <<EOF
{
  "id": "$KERNEL",
  "title": "minifold-train-kernel",
  "code_file": "minifold_kaggle.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": [$SOURCES],
  "competition_sources": [],
  "kernel_sources": [$KSOURCES]
}
EOF
sleep 30   # give Kaggle a moment to process new dataset versions
$KAGGLE kernels push -p "$STAGE/kernel" --accelerator NvidiaTeslaT4
echo "Session started. Check with: bash scripts/kaggle/push_kaggle.sh status"
rm -rf "$STAGE"
