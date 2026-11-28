#!/usr/bin/env bash
set -euo pipefail
trap 'ncm_exit_status=$?; printf "\a" || true; exit "$ncm_exit_status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
CONTROL="$BASE/codec-deterministic-decoder-control"
FOLLOW="$BASE/codec-decoder-control-followup"
HOLD="$BASE/codec-diverse-5k-fresh-holdout"
OUT="$BASE/codec-prefix-offset-holdout"
for f in "$MODEL/config.yaml" "$CONTROL/decoder.pt" "$FOLLOW/holdout.jsonl" "$HOLD/methods.jsonl"; do
 [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
for f in "$OUT/holdout.jsonl" "$OUT/holdout.report.json" "$OUT/holdout.codes.pt"; do
 [ ! -e "$f" ] || { echo "Existing output: $f; stopping to preserve it." >&2; exit 1; }
done
mkdir -p "$OUT"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.codec_prefix_offset_search --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$HOLD/methods.jsonl" --baseline "$FOLLOW/holdout.jsonl" --output "$OUT/holdout.jsonl" --offsets 0 4 8 16 --device cuda
