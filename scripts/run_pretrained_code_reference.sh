#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/pretrained-code-reference"
PROBE="$BASE/hierarchy-free-running-screen"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
for f in "$OUT/results.json" "$OUT/results.jsonl"; do [ ! -e "$f" ] || { echo "Existing output: $f" >&2; exit 1; }; done
for f in "$PROBE/results.json" "$PROBE/results.jsonl"; do [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }; done
if pgrep -f '[p]ython([0-9.]*)? .*(training[.](train_tokenizer|train_generator)|evaluation[.]train_hierarchy_predictability_probe)' >/dev/null; then echo 'Another trainer is running.' >&2; exit 1; fi
stage=reference
timeout 3600 .venv/bin/python -m evaluation.evaluate_pretrained_code_reference --config "$BASE/codec-diverse-data-5k/config.yaml" \
  --input data/mycode/godot-csharp-method-pairs-ctx256-prompt64/validation.jsonl --probe-results "$PROBE/results.json" \
  --probe-predictions "$PROBE/results.jsonl" --output "$OUT/results.json" --device cuda
