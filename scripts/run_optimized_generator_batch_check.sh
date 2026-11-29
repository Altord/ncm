#!/usr/bin/env bash
set -euo pipefail
trap 'ncm_exit_status=$?; printf "\a" || true; exit "$ncm_exit_status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
CONTROL="$BASE/codec-deterministic-decoder-control"
CONFIRM="$BASE/codec-frozen-confirmation"
OUT="$BASE/codec-optimized-generator-batch"
for f in "$MODEL/config.yaml" "$CONTROL/decoder.pt" "$CONFIRM/methods.jsonl" "$CONFIRM/latent512.jsonl" "$CONFIRM/latent512.report.json"; do
 [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
[ ! -e "$OUT/report.json" ] || { echo "Existing output: $OUT/report.json; stopping to preserve it." >&2; exit 1; }
mkdir -p "$OUT"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python evaluation/benchmark_generator_batch.py --codec-config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --optimized-targets "$CONFIRM/latent512.jsonl" --source-input "$CONFIRM/methods.jsonl" --predict-level0 \
 --device cuda --precision bf16 --batch-size 1 --output "$OUT/report.json"
