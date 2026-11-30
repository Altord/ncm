#!/usr/bin/env bash
# Prepared continuation on consumed project methods; launch only on user signal.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
SRC="$BASE/codec-accelerated-fresh-confirmation"
OUT="$BASE/codec-accelerated-continuation"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
for f in "$MODEL/config.yaml" "$CODEC" "$SRC/methods.jsonl" "$SRC/baseline.jsonl" "$SRC/baseline.report.json" "$SRC/accelerated.jsonl" "$SRC/accelerated.report.json" "$SRC/reference.jsonl" "$SRC/reference.report.json"; do
  [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then echo 'Trainer already running.' >&2; exit 1; fi
for spec in rate01:.1 rate02:.2; do
  IFS=: read -r name rate <<< "$spec"; marker="$OUT/$name.done"
  if [ -f "$marker" ]; then sha256sum -c "$marker" >/dev/null || { echo "Digest mismatch: $name" >&2; exit 1; }; echo "Reusing $name"; continue; fi
  for f in "$OUT/$name.jsonl" "$OUT/$name.report.json"; do [ ! -e "$f" ] || { echo "Partial output exists: $f" >&2; exit 1; }; done
  stage=$name; echo "Starting $name"
  if timeout 2400 .venv/bin/python -m evaluation.codec_latent_search \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$SRC/methods.jsonl" \
    --baseline "$SRC/baseline.jsonl" --initial-search "$SRC/accelerated.jsonl" \
    --output "$OUT/$name.jsonl" --steps 256 --lr "$rate" --device cuda >"$OUT/$name.log" 2>&1; then :; else
    code=$?; tail -n 20 "$OUT/$name.log" >&2; exit "$code"
  fi
  sha256sum "$OUT/$name.jsonl" "$OUT/$name.report.json" >"$marker.tmp"; mv "$marker.tmp" "$marker"
  echo "Finished $name"
done
stage=summary
.venv/bin/python - "$OUT" "$SRC" <<'PY'
import json,sys
from pathlib import Path
out,src=map(Path,sys.argv[1:]); path=out/'summary.json'
if path.exists(): print(f'Preserving {path}'); raise SystemExit(0)
files={'initial':src/'accelerated','old_reference':src/'reference','rate01':out/'rate01','rate02':out/'rate02'}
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
summary={'results':result,'scope':'Two independent 256-step known-input continuations from the same searched VQ streams.',
         'limitations':'Previously consumed 60-method development set; original target tokens select indices. Stage timing excludes prior pipeline and loading. No new held-out data, generator, behavior or compile test.'}
with path.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
print(f'Batch complete: {path}')
PY
