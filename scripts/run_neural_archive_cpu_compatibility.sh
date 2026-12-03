#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/neural-archive-cpu-compatibility"
ARCHIVE="$BASE/neural-archive-cpu-roundtrip/archive.hac"
MODEL="$BASE/hierarchy-predictability-extended/seed42-hierarchy.pt"
mkdir -p "$OUT"
[ -f "$ARCHIVE" ] || { echo "Missing CPU-written archive: $ARCHIVE" >&2; exit 1; }
[ ! -e "$OUT/summary.json" ] || { echo 'Existing report; stopping to preserve it.' >&2; exit 1; }
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
for name in cpu1 cpu2 cpu4 gpu4; do
  for ext in jsonl report.json log status; do [ ! -e "$OUT/$name.$ext" ] || { echo "Existing output: $OUT/$name.$ext" >&2; exit 1; }; done
done
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
for spec in cpu1:cpu:1 cpu2:cpu:2 cpu4:cpu:4 gpu4:cuda:4; do
  IFS=: read -r name device threads <<< "$spec"
  stage="$name"
  echo "Testing $name"
  if OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" timeout 900 \
    .venv/bin/python -m evaluation.decode_neural_hierarchy_archive \
    --config "$BASE/codec-diverse-data-5k/config.yaml" --checkpoint "$MODEL" \
    --archive "$ARCHIVE" --output "$OUT/$name.jsonl" --device "$device" >"$OUT/$name.log" 2>&1; then
    echo 0 >"$OUT/$name.status"
  else
    status=$?; echo "$status" >"$OUT/$name.status"
    echo "$name failed (exit $status); see $OUT/$name.log"
  fi
done
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); results = {}
for name in ('cpu1', 'cpu2', 'cpu4', 'gpu4'):
    status = int((root / f'{name}.status').read_text().strip())
    report = root / f'{name}.report.json'
    log = (root / f'{name}.log').read_text(encoding='utf-8', errors='replace')
    results[name] = {'exit_status': status, 'report': json.loads(report.read_text()) if report.exists() else None,
                     'checksum_mismatch': 'checksum mismatch' in log,
                     'error_tail': log.splitlines()[-4:] if status else []}
out = {'results': results, 'scope': 'Fresh-process decoding of a CPU-written known-input archive on one machine; thread-count and device screen.',
       'limitations': 'Not cross-machine or software-version testing. Checksums detect record mismatches; no generator test.'}
(root / 'summary.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
print(json.dumps(out, indent=2))
PY
