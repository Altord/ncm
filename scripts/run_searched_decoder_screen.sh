#!/usr/bin/env bash
# Prepared decoder-only screen; launch only on user signal.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
TRAIN="$BASE/codec-encoder-search-batch-v1"
DEV="$BASE/codec-frozen-confirmation"
PROJECT="$BASE/codec-accelerated-fresh-confirmation"
OUT="$BASE/codec-searched-decoder-screen"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
if [ -e "$OUT/decoder.pt" ] || [ -e "$OUT/decoder.report.json" ] || [ -e "$OUT/project.json" ]; then echo 'Existing output; preserve and inspect.' >&2; exit 1; fi
stage=train
.venv/bin/python -m training.train_searched_codec_decoder --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --train "$TRAIN/train.jsonl" --teacher "$TRAIN/teacher.jsonl" --validation "$DEV/methods.jsonl" --validation-search "$DEV/latent512.jsonl" \
  --output "$OUT/decoder.pt" --steps 500 --validate-every 250 --batch-size 8 --lr .00001 --seed 42 --device cuda
stage=project_comparison
.venv/bin/python -m evaluation.compare_searched_codec_decoders --config "$MODEL/config.yaml" --checkpoint "$CODEC" --candidate "$OUT/decoder.pt" \
  --input "$PROJECT/methods.jsonl" --search "$PROJECT/accelerated.jsonl" --output "$OUT/project.json" --device cuda
echo "Screen complete: $OUT/project.json"
