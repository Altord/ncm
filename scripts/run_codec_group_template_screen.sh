#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-group-template-screen"
DIRECT="$BASE/codec-direct-stream-padding-pipeline"
SEARCH="$BASE/codec-levelwise-padding-archive"
CUTS="$BASE/codec-levelwise-padding-screen"
mkdir -p "$OUT"
for name in direct60 external70 searched60; do for ext in jsonl report.json; do
  [ ! -e "$OUT/$name.$ext" ] || { echo "Existing output: $OUT/$name.$ext" >&2; exit 1; }
done; done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|finetune_stochastic_codec_decoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_codec_group_template
for spec in \
  "direct60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl:$DIRECT/methods60.direct.jsonl:$DIRECT/methods60.cuts.jsonl:$DIRECT/methods60.archive.ntp" \
  "external70:$BASE/codec-external-methods/methods.jsonl:$DIRECT/external70.direct.jsonl:$DIRECT/external70.cuts.jsonl:$DIRECT/external70.archive.ntp" \
  "searched60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl:$BASE/codec-accelerated-continuation/rate02.jsonl:$CUTS/methods60.jsonl:$SEARCH/methods60.ntp"; do
  IFS=: read -r name input search choices archive <<< "$spec"; stage=$name
  timeout 3600 .venv/bin/python -m evaluation.codec_group_template_screen \
    --config "$BASE/codec-diverse-data-5k/config.yaml" --checkpoint "$BASE/codec-deterministic-decoder-control/decoder.pt" \
    --input "$input" --search "$search" --choices "$choices" --archive "$archive" --output "$OUT/$name.jsonl" \
    --block 32 --batch-size 8
done
