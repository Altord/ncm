#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/neural-archive-cpu-roundtrip"
MODELS="$BASE/hierarchy-predictability-extended"
mkdir -p "$OUT"
for f in "$OUT/archive.hac" "$OUT/archive.report.json" "$OUT/decoded.jsonl" "$OUT/decoded.report.json"; do
  [ ! -e "$f" ] || { echo "Existing output: $f; stopping to preserve it." >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
stage=encode
timeout 3600 .venv/bin/python -m evaluation.measure_neural_hierarchy_archive \
  --config "$BASE/codec-diverse-data-5k/config.yaml" \
  --input "$BASE/codec-accelerated-fresh-confirmation/methods.jsonl" \
  --checkpoint "$MODELS/seed42-hierarchy.pt" --training-report "$MODELS/seed42-hierarchy.json" \
  --output "$OUT/archive" --mode hierarchy --omit-prompt --device cpu
stage=fresh-process-decode
timeout 3600 .venv/bin/python -m evaluation.decode_neural_hierarchy_archive \
  --config "$BASE/codec-diverse-data-5k/config.yaml" --checkpoint "$MODELS/seed42-hierarchy.pt" \
  --archive "$OUT/archive.hac" --output "$OUT/decoded.jsonl" --device cpu
stage=verify
.venv/bin/python - "$BASE/codec-accelerated-fresh-confirmation/methods.jsonl" "$OUT/decoded.jsonl" <<'PY'
import json, sys
from pathlib import Path
source = [json.loads(s) for s in Path(sys.argv[1]).read_text(encoding='utf-8').splitlines() if s.strip()]
decoded = [json.loads(s) for s in Path(sys.argv[2]).read_text(encoding='utf-8').splitlines() if s.strip()]
if len(source) != len(decoded) or any(row['index'] != i or row['text'] != source[i]['target'] for i, row in enumerate(decoded)):
    raise SystemExit('Fresh-process decoded output differs from source.')
print(f'Fresh CPU process restored {len(decoded)}/{len(source)} source records exactly.')
print('CPU-only reproducibility on this machine; other systems and software versions remain untested.')
PY
