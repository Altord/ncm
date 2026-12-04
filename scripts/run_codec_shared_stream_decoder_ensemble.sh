#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-shared-stream-decoder-ensemble"
TRAINED="$BASE/codec-hard-token-decoder-batch"
CONTROL="$BASE/codec-deterministic-decoder-control"
mkdir -p "$OUT"
for name in methods external project60; do for ext in jsonl report.json; do
  [ ! -e "$OUT/$name.$ext" ] || { echo "Existing output: $OUT/$name.$ext" >&2; exit 1; }
done; done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|finetune_stochastic_codec_decoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_codec_shared_stream_decoder_ensemble
for spec in "methods:$BASE/codec-method-boundary-rare-repeat/heldout-methods.jsonl:$CONTROL/methods.jsonl" \
            "external:$BASE/codec-external-methods/methods.jsonl:$CONTROL/external.jsonl" \
            "project60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl:$BASE/codec-accelerated-fresh-confirmation/baseline.jsonl"; do
  IFS=: read -r name input baseline <<< "$spec"; stage=$name
  timeout 1800 .venv/bin/python -m evaluation.codec_shared_stream_decoder_ensemble \
    --config "$BASE/codec-diverse-data-5k/config.yaml" --control "$CONTROL/decoder.pt" \
    --mix01 "$TRAINED/mix01/decoder.pt" --mix03 "$TRAINED/mix03/decoder.pt" \
    --input "$input" --control-rows "$baseline" --mix01-rows "$TRAINED/mix01/$name.jsonl" \
    --mix03-rows "$TRAINED/mix03/$name.jsonl" --output "$OUT/$name.jsonl" --batch-size 4
done
