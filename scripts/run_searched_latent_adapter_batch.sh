#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-searched-latent-adapter-batch"
TRAIN="$BASE/codec-encoder-search-batch-v1"
DEV="$BASE/codec-frozen-confirmation"
PROJECT="$BASE/codec-accelerated-fresh-confirmation"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
mkdir -p "$OUT"
for name in identity001 identity01; do for ext in pt report.json test.jsonl; do
  [ ! -e "$OUT/$name.$ext" ] || { echo "Existing output: $OUT/$name.$ext" >&2; exit 1; }
done; done
[ ! -e "$OUT/summary.json" ] || { echo 'Existing summary.' >&2; exit 1; }
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_codec_decoder|train_searched_latent_adapter)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_searched_latent_adapter_gate
.venv/bin/python -m evaluation.test_codec_latent_refiner
for spec in identity001:.01 identity01:.1; do
  name=${spec%%:*}; weight=${spec#*:}; stage="$name training and evaluation"
  timeout 3600 .venv/bin/python -m training.train_searched_latent_adapter \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --train "$TRAIN/train.jsonl" --teacher "$TRAIN/teacher.jsonl" \
    --validation "$DEV/methods.jsonl" --validation-search "$DEV/latent512.jsonl" \
    --test "$PROJECT/methods.jsonl" --test-search "$BASE/codec-accelerated-continuation/rate02.jsonl" \
    --output "$OUT/$name.pt" --steps 500 --batch-size 8 --lr .0001 --identity-weight "$weight" --validate-every 250
done
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); results={}
for name in ('identity001','identity01'):
    r=json.loads((out/f'{name}.report.json').read_text())
    results[name]={k:r[k] for k in ('selected_step','identity_weight','validation_initial','validation_selected','test_initial','test_selected','seconds')}
result={'results':results,'scope':'Frozen-codec searched-latent adapter screen with identity regularization and a development no-regression gate.',
        'limitations':'One seed and 512 training chunks; validation and test projects have been repeatedly inspected. Known-source VQ search needed to produce evaluated streams. No fresh holdout, generation, compilation, behavior or end-to-end cost test.'}
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
PY
