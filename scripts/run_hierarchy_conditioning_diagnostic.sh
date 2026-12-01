#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/hierarchy-conditioning-diagnostic"
MODELS="$BASE/hierarchy-predictability-extended"
INPUT=data/mycode/godot-csharp-method-pairs-ctx256-prompt64/validation.jsonl
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
[ ! -e "$OUT/report.json" ] || { echo 'Existing report; preserve it.' >&2; exit 1; }
if pgrep -f '[p]ython([0-9.]*)? .*(training[.](train_tokenizer|train_generator)|evaluation[.]train_hierarchy_predictability_probe)' >/dev/null; then echo 'Another trainer is running.' >&2; exit 1; fi
.venv/bin/python -m evaluation.test_hierarchy_probe_mask
.venv/bin/python -m evaluation.test_hierarchy_conditioning
stage=diagnosis
timeout 1800 .venv/bin/python -m evaluation.diagnose_hierarchy_conditioning --config "$BASE/codec-diverse-data-5k/config.yaml" \
  --input "$INPUT" --models "$MODELS" --output "$OUT/report.json" --batch-size 4 --device cuda
