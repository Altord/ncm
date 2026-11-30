#!/usr/bin/env bash
# Prepared known-input development screen; launch only on user signal.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
SRC="$BASE/codec-accelerated-fresh-confirmation"
PREV="$BASE/codec-accelerated-continuation"
OUT="$BASE/codec-latent-noise-batch"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
for f in "$MODEL/config.yaml" "$CODEC" "$SRC/methods.jsonl" "$SRC/baseline.jsonl" "$SRC/baseline.report.json" "$PREV/rate02.jsonl" "$PREV/rate02.report.json"; do
  [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then echo 'Trainer already running.' >&2; exit 1; fi
.venv/bin/python -m evaluation.test_codec_latent_noise
for spec in noise005:.05 noise02:.2; do
  IFS=: read -r name noise <<< "$spec"; marker="$OUT/$name.done"
  if [ -f "$marker" ]; then sha256sum -c "$marker" >/dev/null || { echo "Digest mismatch: $name" >&2; exit 1; }; echo "Reusing $name"; continue; fi
  for f in "$OUT/$name.jsonl" "$OUT/$name.report.json"; do [ ! -e "$f" ] || { echo "Partial output exists: $f" >&2; exit 1; }; done
  stage=$name; echo "Starting $name"
  if timeout 3600 .venv/bin/python -m evaluation.codec_latent_search \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$SRC/methods.jsonl" \
    --baseline "$SRC/baseline.jsonl" --initial-search "$PREV/rate02.jsonl" \
    --output "$OUT/$name.jsonl" --steps 256 --lr .2 --noise-std "$noise" --seed 42 --device cuda >"$OUT/$name.log" 2>&1; then :; else
    code=$?; tail -n 20 "$OUT/$name.log" >&2; exit "$code"
  fi
  sha256sum "$OUT/$name.jsonl" "$OUT/$name.report.json" >"$marker.tmp"; mv "$marker.tmp" "$marker"
  echo "Finished $name"
done
stage=summary
.venv/bin/python - "$OUT" "$PREV" "$BASE/codec-continuation-budget" <<'PY'
import json,sys
from pathlib import Path
out,prev,control=map(Path,sys.argv[1:]); path=out/'summary.json'
if path.exists(): print(f'Preserving {path}'); raise SystemExit(0)
files={'initial':prev/'rate02','no_noise':control/'steps256','noise005':out/'noise005','noise02':out/'noise02'}
def read_rows(p):
    rs=[json.loads(s) for s in p.with_suffix('.jsonl').read_text().splitlines() if s.strip()]
    d={r['id']:r for r in rs}
    if not rs or len(rs)!=len(d): raise SystemExit(f'Invalid IDs: {p}')
    return d
rows={k:read_rows(p) for k,p in files.items()}; initial=rows['initial']
if any(r.keys()!=initial.keys() for r in rows.values()): raise SystemExit('Input IDs differ')
result={}
for name,p in files.items():
    r=json.loads(p.with_suffix('.report.json').read_text()); selected=rows[name]
    result[name]={'exact':r['selected_exact'],'token_errors':r['selected_token_errors'],'stage_seconds':r['seconds'],
                  'gained_exact':sum(v['selected_exact'] and not initial[k]['selected_exact'] for k,v in selected.items()),
                  'lost_exact':sum(initial[k]['selected_exact'] and not v['selected_exact'] for k,v in selected.items())}
summary={'results':result,'scope':'Known-input latent restarts, deterministic record-specific Gaussian noise, one seed.',
         'limitations':'Previously consumed 60-method development set; original target tokens select indices. Stage time excludes prior pipeline and model loading. No independent data, generator, behavior or compile test.'}
with path.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
print(f'Batch complete: {path}')
PY
