#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
SRC="$BASE/codec-new-project-confirmation-2026-12-04"
SEARCH="$BASE/codec-new-project-searched-confirmation"
OUT="$BASE/codec-new-project-failure-followup"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
mkdir -p "$OUT"
for f in diagnostic.json steps128.jsonl steps128.report.json steps128-verification.json steps256.jsonl steps256.report.json steps256-verification.json summary.json; do
  [ ! -e "$OUT/$f" ] || { echo "Existing output: $OUT/$f; stopping to preserve it." >&2; exit 1; }
done
for f in "$SRC/methods.jsonl" "$SRC/baseline.jsonl" "$SEARCH/accelerated.jsonl" "$SEARCH/accelerated.report.json"; do
  [ -f "$f" ] || { echo "Missing input: $f" >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_latent_adapter)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -m evaluation.test_codec_latent_noise
stage=diagnosis
timeout 1800 .venv/bin/python -m evaluation.diagnose_optimized_codec_failures --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$SRC/methods.jsonl" --search "$SEARCH/accelerated.jsonl" --output "$OUT/diagnostic.json" --device cuda
for steps in 128 256; do
  stage="continuation $steps"
  timeout 3600 .venv/bin/python -m evaluation.codec_latent_search --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
    --input "$SRC/methods.jsonl" --baseline "$SRC/baseline.jsonl" --initial-search "$SEARCH/accelerated.jsonl" \
    --output "$OUT/steps$steps.jsonl" --steps "$steps" --lr .2 --device cuda
  stage="verification $steps"
  timeout 1800 .venv/bin/python -m evaluation.verify_codec_latent_streams --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
    --input "$SRC/methods.jsonl" --search "$OUT/steps$steps.jsonl" --output "$OUT/steps$steps-verification.json" --device cuda
done
stage=summary
.venv/bin/python - "$OUT" "$SEARCH" <<'PY'
import json,sys
from pathlib import Path
out,search=map(Path,sys.argv[1:])
def rows(path):
    r=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]; d={x['id']:x for x in r}
    if not r or len(d)!=len(r): raise SystemExit(f'Invalid IDs: {path}')
    return d
initial=rows(search/'accelerated.jsonl'); results={}
for name in ('steps128','steps256'):
    candidate=rows(out/f'{name}.jsonl'); report=json.loads((out/f'{name}.report.json').read_text())
    verify=json.loads((out/f'{name}-verification.json').read_text())
    if candidate.keys()!=initial.keys() or verify['saved_text_matches']!=len(candidate): raise SystemExit(f'Verification mismatch: {name}')
    results[name]={k:report[k] for k in ('examples','initial_exact','selected_exact','initial_token_errors','selected_token_errors','attempts','steps','seconds')}
    results[name]['gained_exact']=sum(not initial[k]['selected_exact'] and v['selected_exact'] for k,v in candidate.items())
    results[name]['lost_exact']=sum(initial[k]['selected_exact'] and not v['selected_exact'] for k,v in candidate.items())
    results[name]['independent_decodes']=verify['saved_text_matches']
diag=json.loads((out/'diagnostic.json').read_text())
result={'diagnostic':{k:diag[k] for k in ('failures','token_errors','methods_by_region','ranks_at_most')},'results':results,
        'scope':'Previously inspected 40-method project set; fixed searched streams and two independent restarts. Original target drives search and offline diagnosis.',
        'limitations':'Continuation timings exclude the prior 838-second batch. True token ranks and target syntax are oracle diagnostics. No new packed size, generation, fresh holdout, compilation or behavior test.'}
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
PY
