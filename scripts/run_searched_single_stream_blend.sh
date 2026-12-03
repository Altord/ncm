#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-searched-single-stream-blend"
MODEL="$BASE/codec-diverse-data-5k"
mkdir -p "$OUT"
for ext in jsonl report.json; do [ ! -e "$OUT/results.$ext" ] || { echo "Existing output: $OUT/results.$ext" >&2; exit 1; }; done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
stage=screen
timeout 1800 .venv/bin/python -m evaluation.codec_single_stream_logit_blend \
  --config "$MODEL/config.yaml" --checkpoint "$BASE/codec-deterministic-decoder-control/decoder.pt" \
  --adapter "$BASE/codec-diverse-latent-refiner-1k/adapter.pt" \
  --adapter-codec "$MODEL/checkpoints/step-00005000.pt" \
  --input "$BASE/codec-accelerated-fresh-confirmation/methods.jsonl" \
  --search "$BASE/codec-accelerated-continuation/rate02.jsonl" --output "$OUT/results.jsonl"
