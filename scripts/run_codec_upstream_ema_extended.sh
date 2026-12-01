#!/usr/bin/env bash
# Extend the predeclared matched EMA screen to two more independent 5k seeds.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
# Reuse the same preflight, config and stage helpers, stopping before the original loops.
source <(sed '/^for seed in 42 1337 2026; do/,$d' scripts/run_codec_upstream_ema_staged.sh)
if [ ! -f "$OUT/summary.json" ] || [ ! -f "$OUT/gate.json" ]; then echo 'Original staged screen is incomplete.' >&2; exit 1; fi
PASS=$(.venv/bin/python -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["passed"]))' "$OUT/gate.json")
if [ "$PASS" != 1 ]; then echo 'Original 1k gate did not pass; refusing 5k extension.' >&2; exit 1; fi
for seed in 1337 2026; do
  for variant in legacy fixed; do
    dir="$OUT/seed${seed}-${variant}-5k"
    make_config "$dir" "$seed" "$variant"
    run_train "$dir" 5000
    run_eval "$dir" 5000 methods "$METHODS"
    run_eval "$dir" 5000 external "$EXTERNAL"
  done
done
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,statistics,sys
from pathlib import Path
p=Path(sys.argv[1]); out=p/'extended-summary.json'
if out.exists(): print(f'Preserving {out}'); raise SystemExit(0)
results={}
for seed in (42,1337,2026):
    results[str(seed)]={}
    for variant in ('legacy','fixed'):
        d=p/f'seed{seed}-{variant}-5k'
        vals=[json.loads(x) for x in (d/'logs/validation.jsonl').read_text().splitlines() if x.strip()]
        r=next(x for x in reversed(vals) if x.get('step')==5000)
        evals={}
        for name in ('methods','external'):
            e=json.loads((d/f'{name}.report.json').read_text())
            evals[name]={k:e[k] for k in ('examples','valid_tokens','valid_token_accuracy','exact_sequence_matches','input_sha256')}
        results[str(seed)][variant]={'validation_accuracy':r['val_token_accuracy'],'validation_exact':r['val_exact_sequence_match_rate'],'evaluations':evals}
    for name in ('methods','external'):
        if results[str(seed)]['legacy']['evaluations'][name]['input_sha256']!=results[str(seed)]['fixed']['evaluations'][name]['input_sha256']:
            raise SystemExit(f'Evaluation input mismatch: {seed} {name}')
diffs=[v['fixed']['validation_accuracy']-v['legacy']['validation_accuracy'] for v in results.values()]
report={'seeds':results,'mean_validation_accuracy_delta':statistics.mean(diffs),
        'scope':'Matched fresh 64-level training: EMA initialization zero versus one, three seeds at 5000 steps.',
        'limitations':'Three seeds on reused datasets; earlier 1k gate selected this extension. No untouched confirmation, compilation, generator, behavior or full encoded-size benchmark.'}
with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
print(f'Batch complete: {out}')
PY
