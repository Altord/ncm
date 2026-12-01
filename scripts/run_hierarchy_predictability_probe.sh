#!/usr/bin/env bash
# Matched small teacher-forced representation probes.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/hierarchy-predictability-probe"
CONFIG="$BASE/codec-diverse-data-5k/config.yaml"
DATA=data/mycode/godot-csharp-method-pairs-ctx256-prompt64
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
for f in "$CONFIG" "$DATA/train.jsonl" "$DATA/validation.jsonl"; do [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }; done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then echo 'Another trainer is running.' >&2; exit 1; fi
.venv/bin/python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4*1024**3, "GPU unavailable or less than 4 GiB free"'
.venv/bin/python -m evaluation.test_hierarchy_probe_mask
for mode in causal hierarchy; do
  stage=$mode
  for f in "$OUT/$mode.json" "$OUT/$mode.pt" "$OUT/$mode.log"; do [ ! -e "$f" ] || { echo "Existing output: $f" >&2; exit 1; }; done
  timeout 3600 .venv/bin/python -m evaluation.train_hierarchy_predictability_probe --config "$CONFIG" --train "$DATA/train.jsonl" \
    --validation "$DATA/validation.jsonl" --output "$OUT/$mode.json" --mode "$mode" --steps 500 --eval-every 250 --batch-size 4 --seed 42 --device cuda >"$OUT/$mode.log" 2>&1
done
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); out=p/'summary.json'
if out.exists(): raise SystemExit('Summary exists')
data={n:json.loads((p/f'{n}.json').read_text()) for n in ('causal','hierarchy')}
if data['causal']['train_sha256']!=data['hierarchy']['train_sha256'] or data['causal']['validation_sha256']!=data['hierarchy']['validation_sha256']:
    raise SystemExit('Dataset mismatch')
with out.open('x',encoding='utf-8') as f: json.dump(data,f,indent=2); f.write('\n')
print(f'Batch complete: {out}')
PY
