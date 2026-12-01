#!/usr/bin/env bash
# Fresh, matched three-seed screens with conditional matched 5k follow-up.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
REF="$BASE/codec-diverse-data-3k"
OUT="$BASE/codec-upstream-ema-staged"
METHODS="$BASE/codec-method-boundary-rare-repeat/heldout-methods.jsonl"
EXTERNAL="$BASE/codec-external-methods/methods.jsonl"
for f in "$REF/config.yaml" "$METHODS" "$EXTERNAL"; do [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }; done
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then echo 'Another trainer is running.' >&2; exit 1; fi
.venv/bin/python -m evaluation.test_ema_init_counts
.venv/bin/python - "$REF/config.yaml" <<'PY'
import json,sys,torch
from pathlib import Path
from omegaconf import OmegaConf
from training.data import sha256_file
c=OmegaConf.load(sys.argv[1]); OmegaConf.resolve(c)
m=json.loads((Path(c.data.cache_dir)/'manifest.json').read_text())
if m['source_sha256']!=sha256_file(c.data.input): raise SystemExit('Training cache source differs')
if not (Path(c.train.validation_cache_dir)/'manifest.json').is_file(): raise SystemExit('Validation cache missing')
if len(c.vqvae.vqvae_vocab_size)!=64 or c.vqvae.vector_quantizer_config.get('kmeans_init',False): raise SystemExit('Unexpected quantizer configuration')
if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 4*1024**3: raise SystemExit('GPU unavailable or less than 4 GiB free')
print('Preflight passed: matching training cache, 64 levels, GPU available.')
PY
make_config() {
  local dir=$1 seed=$2 fixed=$3
  mkdir -p "$dir"
  if [ -f "$dir/config.yaml" ]; then
    .venv/bin/python - "$dir/config.yaml" "$seed" "$fixed" <<'PY'
import sys
from omegaconf import OmegaConf
p,seed,fixed=sys.argv[1:]; c=OmegaConf.load(p)
if int(c.train.seed)!=int(seed) or bool(c.vqvae.vector_quantizer_config.get('ema_init_counts_one',False))!=(fixed=='fixed'):
    raise SystemExit(f'Existing configuration differs: {p}')
PY
    return
  fi
  .venv/bin/python - "$REF/config.yaml" "$dir" "$seed" "$fixed" <<'PY'
import sys
from pathlib import Path
from omegaconf import OmegaConf
source,dir,seed,fixed=sys.argv[1:]
c=OmegaConf.load(source); OmegaConf.resolve(c)
c.vqvae.vector_quantizer_config.ema_init_counts_one=(fixed=='fixed')
c.train.seed=int(seed); c.train.run_dir=dir; c.train.artifact_dir=dir+'/artifact'
c.train.eval_every=1000; c.train.save_every=1000
path=Path(dir)/'config.yaml'
if path.exists(): raise SystemExit('Config already exists')
OmegaConf.save(c,path)
PY
}
run_train() {
  local dir=$1 steps=$2 marker="$1/train.done" checkpoint="$1/checkpoints/step-$(printf '%08d' "$2").pt"
  if [ -f "$marker" ]; then sha256sum -c "$marker" >/dev/null || { echo "Digest mismatch: $marker" >&2; return 1; }; echo "Reusing $dir"; return; fi
  [ ! -e "$dir/checkpoints" ] && [ ! -e "$dir/artifact" ] || { echo "Partial training output: $dir" >&2; return 1; }
  stage="train-$dir"; echo "Starting $stage"
  if timeout 7200 .venv/bin/python -m training.train_tokenizer --config "$dir/config.yaml" --stop-after-steps "$steps" >"$dir/screen.log" 2>&1; then :; else
    local code=$?; tail -n 30 "$dir/screen.log" >&2; return "$code"
  fi
  for f in "$checkpoint" "$dir/logs/validation.jsonl" "$dir/logs/train.jsonl"; do [ -f "$f" ] || { echo "Missing: $f" >&2; return 1; }; done
  sha256sum "$dir/config.yaml" "$checkpoint" "$dir/logs/validation.jsonl" "$dir/logs/train.jsonl" >"$marker.tmp"; mv "$marker.tmp" "$marker"
  echo "Finished $stage"
}
run_eval() {
  local dir=$1 steps=$2 label=$3 input=$4 marker="$1/$3.done" checkpoint="$1/checkpoints/step-$(printf '%08d' "$2").pt"
  if [ -f "$marker" ]; then sha256sum -c "$marker" >/dev/null || { echo "Digest mismatch: $marker" >&2; return 1; }; return; fi
  for f in "$dir/$label.jsonl" "$dir/$label.report.json"; do [ ! -e "$f" ] || { echo "Partial evaluation output: $f" >&2; return 1; }; done
  stage="eval-$dir-$label"; echo "Starting $stage"
  if timeout 1800 .venv/bin/python evaluation/godot_csharp_codec_eval.py --config "$dir/config.yaml" --checkpoint "$checkpoint" --input "$input" --text-key target --code-only --batch-size 8 --output "$dir/$label.jsonl" >"$dir/$label.log" 2>&1; then :; else
    local code=$?; tail -n 20 "$dir/$label.log" >&2; return "$code"
  fi
  sha256sum "$dir/$label.jsonl" "$dir/$label.report.json" >"$marker.tmp"; mv "$marker.tmp" "$marker"
}
for seed in 42 1337 2026; do
  for variant in legacy fixed; do
    dir="$OUT/seed${seed}-${variant}-1k"
    make_config "$dir" "$seed" "$variant"
    run_train "$dir" 1000
    run_eval "$dir" 1000 methods "$METHODS"
    run_eval "$dir" 1000 external "$EXTERNAL"
  done
done
stage=gate
.venv/bin/python - "$OUT" <<'PY'
import json,statistics,sys
from pathlib import Path
p=Path(sys.argv[1]); path=p/'gate.json'
if path.exists(): print('Preserving existing gate.'); raise SystemExit(0)
rows={}
for seed in (42,1337,2026):
    rows[str(seed)]={}
    for variant in ('legacy','fixed'):
        d=p/f'seed{seed}-{variant}-1k'
        val=[json.loads(x) for x in (d/'logs/validation.jsonl').read_text().splitlines() if x.strip()]
        r=next((x for x in reversed(val) if x.get('step')==1000),None)
        if r is None: raise SystemExit(f'Missing step-1000 validation: {d}')
        rows[str(seed)][variant]={'accuracy':r['val_token_accuracy'],'exact_rate':r['val_exact_sequence_match_rate']}
differences=[v['fixed']['accuracy']-v['legacy']['accuracy'] for v in rows.values()]
exact=[v['fixed']['exact_rate']-v['legacy']['exact_rate'] for v in rows.values()]
passed=(sum(x>=0 for x in differences)>=2 and statistics.mean(differences)>=-.002 and statistics.mean(exact)>=-.01)
result={'seed_results':rows,'mean_accuracy_delta':statistics.mean(differences),'mean_exact_rate_delta':statistics.mean(exact),'passed':passed,
        'rule':'Run matched 5k seed 42 only if fixed token accuracy >= legacy in at least 2/3 seeds and mean token accuracy delta >= -0.2 percentage points and mean exact delta >= -1 percentage point. Early screen only; this gate may miss late improvements.'}
with path.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
print(json.dumps(result,indent=2),flush=True)
PY
PASS=$(.venv/bin/python -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["passed"]))' "$OUT/gate.json")
if [ "$PASS" = 1 ]; then
  echo 'Gate passed: launching matched 5k runs from fresh initialization; no resume/dataloader reset.'
  for variant in legacy fixed; do
    dir="$OUT/seed42-${variant}-5k"
    make_config "$dir" 42 "$variant"
    run_train "$dir" 5000
    run_eval "$dir" 5000 methods "$METHODS"
    run_eval "$dir" 5000 external "$EXTERNAL"
  done
else
  echo 'Gate did not pass; matched 5k runs were not started.'
fi
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,statistics,sys,torch
from pathlib import Path
p=Path(sys.argv[1]); out=p/'summary.json'
if out.exists(): print('Preserving existing summary.'); raise SystemExit(0)
gate=json.loads((p/'gate.json').read_text()); results={}
dirs=[p/f'seed{s}-{v}-1k' for s in (42,1337,2026) for v in ('legacy','fixed')]
if gate['passed']: dirs += [p/f'seed42-{v}-5k' for v in ('legacy','fixed')]
for d in dirs:
    steps=5000 if d.name.endswith('5k') else 1000
    vals=[json.loads(x) for x in (d/'logs/validation.jsonl').read_text().splitlines() if x.strip()]
    r=next(x for x in reversed(vals) if x.get('step')==steps)
    rows=[json.loads(x) for x in (d/'logs/train.jsonl').read_text().splitlines() if x.strip()]
    speeds=[x['examples_per_second'] for x in rows if 'examples_per_second' in x]
    state=torch.load(d/'checkpoints'/f'step-{steps:08d}.pt',map_location='cpu',weights_only=False)['model']
    norms={}
    for level in (0,1,32,63):
        count=[k for k in state if k.endswith(f'ema_cluster_size_{level}')]
        weight=[k for k in state if k.endswith(f'embeddings.{level}.weight')]
        if len(count)!=1 or len(weight)!=1: raise SystemExit(f'Invalid state: {d} level {level}')
        c=state[count[0]].float(); w=state[weight[0]].float().norm(dim=-1)
        norms[str(level)]={'counts_below_001':int((c<.01).sum()),'codes':c.numel(),'median_norm':float(w.median()),'max_norm':float(w.max())}
    evals={}
    for dataset in ('methods','external'):
        e=json.loads((d/f'{dataset}.report.json').read_text())
        evals[dataset]={k:e[k] for k in ('examples','valid_tokens','valid_token_accuracy','exact_sequence_matches','input_sha256')}
    results[d.name]={'validation_accuracy':r['val_token_accuracy'],'validation_exact':r['val_exact_sequence_match_rate'],
                     'training_median_examples_per_second':statistics.median(speeds) if speeds else None,'ema_diagnostics':norms,'evaluations':evals}
summary={'gate':gate,'runs':results,'scope':'Matched fresh 64-level training: EMA count initialization 0 vs 1, three short seeds; conditional two fresh 5k runs.',
         'limitations':'Early stopping gate may miss late improvements. 5k uses one seed. Datasets used for evaluation have been repeatedly inspected; no generator, behavioral, independent confirmation, or complete encoded-size benchmark.'}
with out.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
print(f'Batch complete: {out}')
PY
