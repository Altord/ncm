#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODELS="$BASE/hierarchy-predictability-extended"
INPUT="$BASE/codec-accelerated-fresh-confirmation/methods.jsonl"
OUT="$BASE/neural-hierarchy-archive-screen"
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
    --output "$OUT/$name" --mode "$mode" --limit "$limit" --device cuda
done
stage=summary
.venv/bin/python - "$OUT" "$BASE" <<'PY'
import json,sys
from pathlib import Path
out,base=map(Path,sys.argv[1:]); dest=out/'summary.json'
if dest.exists(): raise SystemExit('Summary exists')
rows={name:json.loads((out/f'{name}.report.json').read_text()) for name in ('hierarchy60','causal12')}
refs={'vq_rank':json.loads((base/'vq-rank-archive-screen/projects60.report.json').read_text()),
      'token_hierarchy':json.loads((base/'lossless-token-hierarchy-screen/projects60.report.json').read_text())}
for r in refs.values():
    if r['input_sha256']!=rows['hierarchy60']['input_sha256']: raise SystemExit('Reference input differs')
with dest.open('x',encoding='utf-8') as f: json.dump({'results':rows,'references':refs},f,indent=2); f.write('\n')
print(f'Batch complete: {dest}')
PY
