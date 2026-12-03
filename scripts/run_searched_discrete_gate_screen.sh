#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-searched-discrete-gate-screen"
SRC="$BASE/codec-accelerated-fresh-confirmation"
MODEL="$BASE/codec-diverse-data-5k"
mkdir -p "$OUT"
for ext in jsonl report.json; do [ ! -e "$OUT/results.$ext" ] || { echo "Existing output: $OUT/results.$ext" >&2; exit 1; }; done
[ ! -e "$OUT/verification.json" ] || { echo 'Existing verification output.' >&2; exit 1; }
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_codec_discrete_gate_search
stage=screen
timeout 3600 .venv/bin/python -m evaluation.codec_discrete_gate_search \
  --config "$MODEL/config.yaml" --checkpoint "$BASE/codec-deterministic-decoder-control/decoder.pt" \
  --input "$SRC/methods.jsonl" --baseline "$SRC/baseline.jsonl" \
  --initial-search "$BASE/codec-accelerated-continuation/rate02.jsonl" --output "$OUT/results.jsonl" \
  --steps 64 --candidates 16 --proposal-budget 128 --lr .25
stage=verify
timeout 900 .venv/bin/python -m evaluation.verify_codec_latent_streams \
  --config "$MODEL/config.yaml" --checkpoint "$BASE/codec-deterministic-decoder-control/decoder.pt" \
  --input "$SRC/methods.jsonl" --search "$OUT/results.jsonl" --output "$OUT/verification.json"
