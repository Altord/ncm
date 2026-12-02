#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODELS="$BASE/hierarchy-predictability-extended"
INPUT="$BASE/codec-accelerated-fresh-confirmation/methods.jsonl"
PREV="$BASE/neural-hierarchy-archive-screen"
OUT="$BASE/neural-hierarchy-no-prompt-screen"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then echo 'Another trainer is running.' >&2; exit 1; fi
.venv/bin/python -m evaluation.test_arithmetic32
.venv/bin/python -m evaluation.test_neural_hierarchy_archive
for spec in hierarchy60:hierarchy:0 causal12:causal:12; do
  IFS=: read -r name mode limit <<< "$spec"; stage=$name
  for suffix in hac zlib report.json; do [ ! -e "$OUT/$name.$suffix" ] || { echo "Existing output: $OUT/$name.$suffix" >&2; exit 1; }; done
  timeout 3600 .venv/bin/python -m evaluation.measure_neural_hierarchy_archive \
    --config "$BASE/codec-diverse-data-5k/config.yaml" --input "$INPUT" \
    --checkpoint "$MODELS/seed42-$mode.pt" --training-report "$MODELS/seed42-$mode.json" \
    --output "$OUT/$name" --mode "$mode" --limit "$limit" --omit-prompt --device cuda
done
stage=summary
.venv/bin/python - "$OUT" "$PREV" <<'PY'
import json,sys
from pathlib import Path
out,prev=map(Path,sys.argv[1:]); dest=out/'summary.json'
if dest.exists(): raise SystemExit('Summary exists')
result={}
for name in ('hierarchy60','causal12'):
    before=json.loads((prev/f'{name}.report.json').read_text())
    after=json.loads((out/f'{name}.report.json').read_text())
    if before['input_sha256']!=after['input_sha256'] or before['examples']!=after['examples'] or before['checkpoint_sha256']!=after['checkpoint_sha256']:
        raise SystemExit(f'Comparison provenance differs: {name}')
    result[name]={'with_prompt':before,'without_prompt':after}
with dest.open('x',encoding='utf-8') as f: json.dump({'results':result},f,indent=2); f.write('\n')
print(f'Batch complete: {dest}')
PY
