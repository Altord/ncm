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
CONTROL="$BASE/codec-error-weighted-search-batch/control.report.json"
OUT="$BASE/codec-relaxed-latent-search"
mkdir -p "$OUT"
for name in half full; do for ext in jsonl report.json log; do
  [ ! -e "$OUT/$name.$ext" ] || { echo "Existing output: $OUT/$name.$ext" >&2; exit 1; }
done; done
[ -f "$CONTROL" ] && [ ! -e "$OUT/summary.json" ] || { echo 'Missing control or existing summary.' >&2; exit 1; }
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_codec_relaxed_latent
.venv/bin/python -m evaluation.test_codec_error_weighted_search
for spec in half:.5 full:1; do
  name=${spec%%:*}; amount=${spec#*:}; stage=$name
  echo "Starting $name"
  if timeout 3600 .venv/bin/python -m evaluation.codec_latent_search \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$SRC/methods.jsonl" \
    --baseline "$SRC/baseline.jsonl" --initial-search "$INITIAL" --output "$OUT/$name.jsonl" \
    --steps 128 --lr .2 --relaxation "$amount" --device cuda >"$OUT/$name.log" 2>&1; then
    echo "Finished $name"
  else
    status=$?; tail -n 20 "$OUT/$name.log" >&2; exit "$status"
  fi
done
stage=summary
.venv/bin/python - "$OUT" "$CONTROL" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); paths={'control':Path(sys.argv[2]),'half':root/'half.report.json','full':root/'full.report.json'}
reports={name:json.loads(path.read_text()) for name,path in paths.items()}
control=reports['control']
for name,r in reports.items():
    if any(r[k]!=control[k] for k in ('input_sha256','codec_sha256','steps','lr','initial_exact','initial_token_errors')):
        raise SystemExit(f'Control metadata mismatch: {name}')
summary={name:{k:r[k] for k in ('examples','initial_exact','selected_exact','initial_token_errors','selected_token_errors','attempts','steps','seconds')} for name,r in reports.items()}
result={'results':summary,'scope':'Known-input search on reused 60-method data. Half/full relax continuous latents during optimization, but every selected output must decode from discrete VQ indices.',
        'limitations':'Prior control was run separately on the same machine; timings are not a controlled benchmark. No fresh holdout, generation, compilation, behavior or packed-size test. Full 64-level VQ stream unchanged.'}
(root/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
PY
