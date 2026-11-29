#!/usr/bin/env bash
set -euo pipefail
trap 'ncm_exit_status=$?; printf "\a" || true; exit "$ncm_exit_status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
CONTROL="$BASE/codec-deterministic-decoder-control"
OUT="$BASE/codec-frozen-confirmation"
for f in "$MODEL/config.yaml" "$CONTROL/decoder.pt" "$OUT/methods.jsonl" "$OUT/latent512.jsonl" "$OUT/verification.json" "$OUT/streams.report.json"; do
 [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
[ ! -e "$OUT/index-comparison.json" ] || { echo 'Existing index comparison; stopping to preserve it.' >&2; exit 1; }
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.compare_optimized_vq_indices --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$OUT/methods.jsonl" --search "$OUT/latent512.jsonl" --output "$OUT/index-comparison.json" --device cuda
.venv/bin/python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); baseline=json.loads((root/'baseline.report.json').read_text())
print('\n=== Fixed search stages ===')
print(f"baseline: {baseline['exact_sequence_matches']}/{baseline['examples']} exact, {baseline['valid_token_accuracy']:.2%} token accuracy")
for name in ('stochastic','offsets','combined','gradient','latent64','latent128','latent512'):
 r=json.loads((root/f'{name}.report.json').read_text())
 errors=r.get('selected_token_errors',r.get('selected_errors'))
 print(f"{name}: {r['selected_exact']}/{r['examples']} exact, {errors} token errors")
print('Stage timestamps are in experiment.log. Original is used at encoder selection; no generator was trained or assessed.')
PY
