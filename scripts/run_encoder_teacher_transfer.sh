#!/usr/bin/env bash
set -euo pipefail
trap 'status=$?; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."

BASE=runs/context256-codec-comparison
BATCH="$BASE/codec-encoder-search-batch-v1"
CODEC="$BASE/codec-diverse-data-5k"
OUT="$BASE/codec-encoder-teacher-transfer"
mkdir -p "$OUT"
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 .venv/bin/python -m evaluation.diagnose_encoder_teacher_transfer \
  --config "$CODEC/config.yaml" --baseline "$BASE/codec-deterministic-decoder-control/decoder.pt" \
  --candidate "$BATCH/aligned05.pt" --train "$BATCH/train.jsonl" \
  --teacher "$BATCH/teacher.jsonl" --output "$OUT/report.json" --device cuda
