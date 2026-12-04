#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-levelwise-padding-screen"
CHOICES="$BASE/codec-padding-template-text-preserving"
mkdir -p "$OUT"
for name in methods60 methods54; do for ext in jsonl report.json; do
  [ ! -e "$OUT/$name.$ext" ] || { echo "Existing output: $OUT/$name.$ext" >&2; exit 1; }
done; done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_codec_levelwise_padding
for spec in "methods60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl:$BASE/codec-accelerated-continuation/rate02.jsonl" \
            "methods54:$BASE/codec-frozen-confirmation/methods.jsonl:$BASE/codec-frozen-confirmation/latent512.jsonl"; do
  IFS=: read -r name input search <<< "$spec"; stage=$name
  timeout 3600 .venv/bin/python -m evaluation.codec_levelwise_padding_screen \
    --config "$BASE/codec-diverse-data-5k/config.yaml" --checkpoint "$BASE/codec-deterministic-decoder-control/decoder.pt" \
    --input "$input" --search "$search" --choices "$CHOICES/$name.jsonl" --output "$OUT/$name.jsonl"
done
