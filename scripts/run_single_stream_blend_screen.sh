#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-single-stream-blend"
MODEL="$BASE/codec-diverse-data-5k"
ADAPTER="$BASE/codec-diverse-latent-refiner-1k/adapter.pt"
mkdir -p "$OUT"
for name in methods external confirmation; do
  for ext in jsonl report.json; do [ ! -e "$OUT/$name.$ext" ] || { echo "Existing output: $OUT/$name.$ext" >&2; exit 1; }; done
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
for spec in "methods:$BASE/codec-method-boundary-rare-repeat/heldout-methods.jsonl" "external:$BASE/codec-external-methods/methods.jsonl" "confirmation:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl"; do
  name=${spec%%:*}; input=${spec#*:}; stage=$name
  timeout 1800 .venv/bin/python -m evaluation.codec_single_stream_logit_blend \
    --config "$MODEL/config.yaml" --checkpoint "$MODEL/checkpoints/step-00005000.pt" \
    --adapter "$ADAPTER" --input "$input" --output "$OUT/$name.jsonl"
done
