#!/usr/bin/env bash
# Prepared development screen using existing checkpoints; launch only on user signal.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
SRC="$BASE/codec-accelerated-fresh-confirmation"
SEARCH="$BASE/codec-accelerated-continuation/rate02"
MODELS="$BASE/codec-upstream-ema-staged"
OUT="$BASE/codec-saved-model-rescue-screen"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
for f in "$SRC/methods.jsonl" "$SEARCH.jsonl" "$SEARCH.report.json" "$MODELS/extended-summary.json"; do
  [ -f "$f" ] || { echo "Missing input: $f" >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then echo 'Trainer already running.' >&2; exit 1; fi
.venv/bin/python - "$BASE/codec-diverse-data-5k/config.yaml" "$MODELS" <<'PY'
import sys
from pathlib import Path
from omegaconf import OmegaConf
reference,root=sys.argv[1:]; reference=OmegaConf.load(reference); OmegaConf.resolve(reference)
expected=OmegaConf.to_container(reference.tokenizer,resolve=True)
for seed in (42,1337,2026):
    for variant in ('legacy','fixed'):
        d=Path(root)/f'seed{seed}-{variant}-5k'
        if not (d/'train.done').is_file(): raise SystemExit(f'Missing completed training marker: {d}')
        cfg=OmegaConf.load(d/'config.yaml'); OmegaConf.resolve(cfg)
        if OmegaConf.to_container(cfg.tokenizer,resolve=True)!=expected: raise SystemExit(f'Tokenizer config differs: {d}')
        if not (d/'checkpoints/step-00005000.pt').is_file(): raise SystemExit(f'Missing checkpoint: {d}')
print('Saved model configurations and tokenizer settings match.')
PY
for seed in 42 1337 2026; do
  for variant in legacy fixed; do
    name="seed${seed}-${variant}"; d="$MODELS/$name-5k"; marker="$OUT/$name.done"
    sha256sum -c "$d/train.done" >/dev/null || { echo "Training digest mismatch: $d" >&2; exit 1; }
    if [ -f "$marker" ]; then sha256sum -c "$marker" >/dev/null || { echo "Digest mismatch: $name" >&2; exit 1; }; echo "Reusing $name"; continue; fi
    for f in "$OUT/$name.jsonl" "$OUT/$name.report.json"; do [ ! -e "$f" ] || { echo "Partial output: $f" >&2; exit 1; }; done
    stage=$name; echo "Starting $name"
    if timeout 1800 .venv/bin/python evaluation/godot_csharp_codec_eval.py --config "$d/config.yaml" --checkpoint "$d/checkpoints/step-00005000.pt" \
      --input "$SRC/methods.jsonl" --text-key target --code-only --batch-size 8 --output "$OUT/$name.jsonl" >"$OUT/$name.log" 2>&1; then :; else
      code=$?; tail -n 20 "$OUT/$name.log" >&2; exit "$code"
    fi
    sha256sum "$OUT/$name.jsonl" "$OUT/$name.report.json" >"$marker.tmp"; mv "$marker.tmp" "$marker"
    echo "Finished $name"
  done
done
stage=summary
.venv/bin/python - "$SRC/methods.jsonl" "$SEARCH.jsonl" "$OUT" <<'PY'
import hashlib,json,sys
from pathlib import Path
source,search,out=map(Path,sys.argv[1:]); dest=out/'summary.json'
if dest.exists(): print(f'Preserving {dest}'); raise SystemExit(0)
def rows(p):
    rs=[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]; d={r['id']:r for r in rs}
    if not rs or len(rs)!=len(d): raise SystemExit(f'Invalid IDs: {p}')
    return d
truth=rows(source); base=rows(search)
sha=hashlib.sha256(source.read_bytes()).hexdigest()
meta=json.loads(search.with_suffix('.report.json').read_text())
if truth.keys()!=base.keys() or meta['input_sha256']!=sha: raise SystemExit('Baseline provenance differs')
chosen={k:{'text':v['selected'],'errors':v['selected_token_errors'],'model':'searched_baseline'} for k,v in base.items()}
initial=sum(v['selected']==truth[k]['target'] for k,v in base.items())
models={}
for seed in (42,1337,2026):
    for variant in ('legacy','fixed'):
        name=f'seed{seed}-{variant}'; candidate=rows(out/f'{name}.jsonl')
        report=json.loads((out/f'{name}.report.json').read_text())
        if candidate.keys()!=truth.keys() or report['input_sha256']!=sha: raise SystemExit(f'Input differs: {name}')
        direct=0; selected=0
        for key,row in candidate.items():
            if row['target']!=truth[key]['target']: raise SystemExit(f'Target mismatch: {key}')
            direct+=row['reconstructed']==row['target']
            errors=row['valid_token_count']-row['correct_tokens']
            if errors<chosen[key]['errors']:
                chosen[key]={'text':row['reconstructed'],'errors':errors,'model':name}; selected+=1
        models[name]={'direct_exact':direct,'newly_selected_by_token_errors':selected}
final=sum(v['text']==truth[k]['target'] for k,v in chosen.items())
result={'examples':len(truth),'baseline_exact':initial,'selected_exact':final,'gained_exact':sum(v['text']==truth[k]['target'] and base[k]['selected']!=truth[k]['target'] for k,v in chosen.items()),
        'lost_exact':sum(v['text']!=truth[k]['target'] and base[k]['selected']==truth[k]['target'] for k,v in chosen.items()),
        'selected_by_model':{n:sum(v['model']==n for v in chosen.values()) for n in ('searched_baseline',*models)},'models':models,'input_sha256':sha,
        'scope':'Known-input encoder chooses one of the existing searched baseline or six direct 64-level models using original token-error counts; original bytes score offline.',
        'limitations':'Reused 60-method development set; target required at encoder. Saved evaluations contain text, not the candidate VQ streams: candidate streams and model IDs must be encoded and verified before deployment. Six model evaluations add compute and require matching model checkpoints; no packed size or end-to-end runtime benchmark. Matching tokenizer configuration does not verify tokenizer file identity. No generation, compile, behavior or independent evaluation.'}
with dest.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
print(f'Batch complete: {dest}')
PY
