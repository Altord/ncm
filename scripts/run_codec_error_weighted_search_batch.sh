#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
SRC="$BASE/codec-accelerated-fresh-confirmation"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
INITIAL="$BASE/codec-accelerated-continuation/rate02.jsonl"
OUT="$BASE/codec-error-weighted-search-batch"
mkdir -p "$OUT"
for name in control weight4 weight16; do
  for ext in jsonl report.json log; do [ ! -e "$OUT/$name.$ext" ] || { echo "Existing output: $OUT/$name.$ext" >&2; exit 1; }; done
done
[ ! -e "$OUT/summary.json" ] || { echo 'Existing summary; stopping.' >&2; exit 1; }
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_codec_error_weighted_search
.venv/bin/python -m evaluation.test_codec_latent_noise
for spec in control:1 weight4:4 weight16:16; do
  name=${spec%%:*}; weight=${spec#*:}; stage=$name
  echo "Starting $name"
  if timeout 3600 .venv/bin/python -m evaluation.codec_latent_search \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$SRC/methods.jsonl" \
    --baseline "$SRC/baseline.jsonl" --initial-search "$INITIAL" --output "$OUT/$name.jsonl" \
    --steps 128 --lr .2 --error-weight "$weight" --device cuda >"$OUT/$name.log" 2>&1; then
    echo "Finished $name"
  else
    status=$?; tail -n 20 "$OUT/$name.log" >&2; exit "$status"
  fi
done
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); summary={}
for name in ('control','weight4','weight16'):
    report=json.loads((root/f'{name}.report.json').read_text())
    rows=[json.loads(line) for line in (root/f'{name}.jsonl').read_text().splitlines() if line.strip()]
    summary[name]={k:report[k] for k in ('examples','initial_exact','selected_exact','initial_token_errors','selected_token_errors','attempts','steps','error_weight','seconds')}
    summary[name]['gained_exact']=sum(not x['initial_exact'] and x['selected_exact'] for x in rows)
    summary[name]['lost_exact']=sum(x['initial_exact'] and not x['selected_exact'] for x in rows)
result={'results':summary,'scope':'Matched known-input encoder-side search on reused 60-method development set. All variants begin at the same saved searched streams.',
        'limitations':'No new independent holdout, generator, compile, or behavior test. Original code is required for search and scoring; full VQ stream remains large. Timing excludes previous search and data preparation.'}
(root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
PY
