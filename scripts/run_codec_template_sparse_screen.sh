#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-template-sparse-screen"
DIRECT="$BASE/codec-direct-stream-padding-pipeline"
SEARCH="$BASE/codec-levelwise-padding-archive"
CUTS="$BASE/codec-levelwise-padding-screen"
mkdir -p "$OUT"
for name in searched60 searched54 direct60 external70; do
  [ ! -e "$OUT/$name.json" ] || { echo "Existing output: $OUT/$name.json" >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_codec_template_sparse
for spec in \
  "searched60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl:$BASE/codec-accelerated-continuation/rate02.jsonl:$CUTS/methods60.jsonl:$SEARCH/methods60.ntp" \
  "searched54:$BASE/codec-frozen-confirmation/methods.jsonl:$BASE/codec-frozen-confirmation/latent512.jsonl:$CUTS/methods54.jsonl:$SEARCH/methods54.ntp" \
  "direct60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl:$DIRECT/methods60.direct.jsonl:$DIRECT/methods60.cuts.jsonl:$DIRECT/methods60.archive.ntp" \
  "external70:$BASE/codec-external-methods/methods.jsonl:$DIRECT/external70.direct.jsonl:$DIRECT/external70.cuts.jsonl:$DIRECT/external70.archive.ntp"; do
  IFS=: read -r name input search choices archive <<< "$spec"; stage=$name
  timeout 1800 .venv/bin/python -m evaluation.codec_template_sparse_screen \
    --config "$BASE/codec-diverse-data-5k/config.yaml" --checkpoint "$BASE/codec-deterministic-decoder-control/decoder.pt" \
    --input "$input" --search "$search" --choices "$choices" --archive "$archive" --output "$OUT/$name.json"
done
