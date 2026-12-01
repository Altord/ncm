#!/usr/bin/env bash
# Prepared representation baseline; launch only on user signal.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
CODEC="$BASE/codec-diverse-data-5k"
OUT="$BASE/lossless-token-hierarchy-screen"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1
.venv/bin/python -m evaluation.test_lossless_token_hierarchy
for spec in methods54:codec-frozen-confirmation/methods.jsonl projects60:codec-accelerated-fresh-confirmation/methods.jsonl; do
  IFS=: read -r name input <<< "$spec"; stage=$name
  for f in "$OUT/$name.hid" "$OUT/$name.zlib" "$OUT/$name.report.json"; do [ ! -e "$f" ] || { echo "Existing output: $f" >&2; exit 1; }; done
  .venv/bin/python -m evaluation.measure_lossless_token_hierarchy --config "$CODEC/config.yaml" --input "$BASE/$input" --output "$OUT/$name.hid"
done
stage=summary
.venv/bin/python - "$OUT" "$BASE" <<'PY'
import json,sys
from pathlib import Path
out,base=map(Path,sys.argv[1:]); dest=out/'summary.json'
if dest.exists(): raise SystemExit('Summary exists')
results={}
for name,reference in (('methods54',base/'codec-frozen-confirmation/streams.report.json'),('projects60',base/'codec-accelerated-followup/accelerated.report.json')):
    r=json.loads((out/f'{name}.report.json').read_text()); ref=json.loads(reference.read_text())
    if r['input_sha256']!=ref['input_sha256']: raise SystemExit(f'Input mismatch: {name}')
    results[name]={'hierarchy':r,'vq_reference':{k:ref[k] for k in ('examples','container_bytes','source_utf8_bytes','byte_exact','input_sha256')}}
summary={'results':results,'scope':'Lossless deterministic base-token baseline compared with saved known-input VQ containers.',
         'limitations':'Base-token hierarchy contains original tokens, not learned concepts; not a generator result. Models and tokenizer excluded; VQ outputs are lossy, and zlib framing differs by format. Reused datasets.'}
with dest.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
print(f'Batch complete: {dest}')
PY
