#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/neural-rounded-table-screen"
MODEL="$BASE/hierarchy-predictability-extended"
mkdir -p "$OUT"
[ ! -e "$OUT/report.json" ] || { echo 'Existing output; stopping to preserve it.' >&2; exit 1; }
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -m evaluation.test_neural_cdf_portability
stage=diagnostic
timeout 1800 .venv/bin/python -m evaluation.diagnose_neural_cdf_portability \
  --config "$BASE/codec-diverse-data-5k/config.yaml" \
  --input "$BASE/codec-accelerated-fresh-confirmation/methods.jsonl" \
  --checkpoint "$MODEL/seed42-hierarchy.pt" --training-report "$MODEL/seed42-hierarchy.json" \
  --output "$OUT/report.json" --limit 12 --rounded-tables
