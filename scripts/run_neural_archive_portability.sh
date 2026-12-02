#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/neural-archive-portability"
MODELS="$BASE/hierarchy-predictability-extended"
ARCHIVE="$BASE/neural-hierarchy-no-prompt-screen"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
[ ! -e "$OUT/report.json" ] || { echo 'Existing report; preserve it.' >&2; exit 1; }
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then echo 'Another trainer is running.' >&2; exit 1; fi
.venv/bin/python -m evaluation.test_arithmetic32
.venv/bin/python -m evaluation.test_neural_archive_portability
stage=verification
timeout 900 .venv/bin/python -m evaluation.verify_neural_archive_portability --config "$BASE/codec-diverse-data-5k/config.yaml" \
  --checkpoint "$MODELS/seed42-hierarchy.pt" --archive "$ARCHIVE/hierarchy60.hac" \
  --input "$BASE/codec-accelerated-fresh-confirmation/methods.jsonl" --original-report "$ARCHIVE/hierarchy60.report.json" --output "$OUT/report.json"
