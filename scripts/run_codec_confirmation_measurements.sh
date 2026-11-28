#!/usr/bin/env bash
set -euo pipefail
trap 'ncm_exit_status=$?; printf "\a" || true; exit "$ncm_exit_status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
CONTROL="$BASE/codec-deterministic-decoder-control"
OUT="$BASE/codec-frozen-confirmation"
for f in "$MODEL/config.yaml" "$CONTROL/decoder.pt" "$OUT/methods.jsonl" "$OUT/latent512.jsonl" "$OUT/latent512.report.json" "$OUT/verification.json" "$OUT/summary.json"; do
 [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
for f in "$OUT/standalone.jsonl" "$OUT/standalone.report.json" "$OUT/streams.ncm" "$OUT/streams.report.json"; do
 [ ! -e "$f" ] || { echo "Existing output: $f; stopping to preserve it." >&2; exit 1; }
done
if ! command -v dotnet >/dev/null && [ -x "$HOME/.dotnet/dotnet" ]; then export DOTNET_ROOT="$HOME/.dotnet"; export PATH="$DOTNET_ROOT:$PATH"; fi
command -v dotnet >/dev/null || { echo 'dotnet SDK not found.' >&2; exit 1; }
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.compile_frozen_codec_subset --input "$OUT/methods.jsonl" --search "$OUT/latent512.jsonl" --output "$OUT/standalone.jsonl"
.venv/bin/python -m evaluation.measure_frozen_codec_container --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$OUT/methods.jsonl" --search "$OUT/latent512.jsonl" --output "$OUT/streams.ncm" --device cuda
