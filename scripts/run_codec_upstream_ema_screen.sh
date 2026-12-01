#!/usr/bin/env bash
# Matched fresh-training screen of upstream EMA initialization, prepared for user launch.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
REF="$BASE/codec-diverse-data-3k"
OUT="$BASE/codec-upstream-ema-init-screen"
for f in "$REF/config.yaml" "$BASE/codec-method-boundary-rare-repeat/heldout-methods.jsonl" "$BASE/codec-external-methods/methods.jsonl"; do
  [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
mkdir -p "$OUT"
for name in legacy fixed; do
  [ ! -e "$OUT/$name/config.yaml" ] && [ ! -e "$OUT/$name/checkpoints" ] || { echo "Existing output for $name; preserve and inspect." >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then echo 'Trainer already running.' >&2; exit 1; fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_ema_init_counts
stage=configuration
.venv/bin/python - "$REF/config.yaml" "$OUT" <<'PY'
import json,sys
from pathlib import Path
from omegaconf import OmegaConf
from training.data import sha256_file
source,root=sys.argv[1:]
for name,fixed in (('legacy',False),('fixed',True)):
    cfg=OmegaConf.load(source); OmegaConf.resolve(cfg)
    manifest=json.loads((Path(cfg.data.cache_dir)/'manifest.json').read_text())
    if manifest['source_sha256']!=sha256_file(cfg.data.input): raise SystemExit('Training cache source differs')
    if len(cfg.vqvae.vqvae_vocab_size)!=64: raise SystemExit('Expected 64 levels')
    if cfg.vqvae.vector_quantizer_config.get('kmeans_init',False): raise SystemExit('Expected k-means disabled')
    cfg.vqvae.vector_quantizer_config.ema_init_counts_one=fixed
    d=Path(root)/name; d.mkdir(parents=True,exist_ok=True)
    cfg.train.run_dir=str(d); cfg.train.artifact_dir=str(d/'artifact')
    cfg.train.eval_every=1000; cfg.train.save_every=1000
    OmegaConf.save(cfg,d/'config.yaml')
print('Fresh matched 1k runs: same seed/data/schedule; only EMA initial counts differ.')
PY
for name in legacy fixed; do
  stage="train-$name"
  timeout 1800 .venv/bin/python -m training.train_tokenizer --config "$OUT/$name/config.yaml" --stop-after-steps 1000 >"$OUT/$name/train-screen.log" 2>&1
  for set in methods external; do
    stage="eval-$name-$set"
    if [ "$set" = methods ]; then INPUT="$BASE/codec-method-boundary-rare-repeat/heldout-methods.jsonl"; else INPUT="$BASE/codec-external-methods/methods.jsonl"; fi
    timeout 1800 .venv/bin/python evaluation/godot_csharp_codec_eval.py --config "$OUT/$name/config.yaml" --checkpoint "$OUT/$name/checkpoints/step-00001000.pt" \
      --input "$INPUT" --text-key target --code-only --batch-size 8 --output "$OUT/$name/$set.jsonl" >"$OUT/$name/$set-screen.log" 2>&1
  done
done
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,statistics,sys
from pathlib import Path
import torch
p=Path(sys.argv[1]); out=p/'summary.json'
if out.exists(): raise SystemExit('Summary exists')
results={}
for name in ('legacy','fixed'):
    results[name]={}
    for dataset in ('methods','external'):
        r=json.loads((p/name/f'{dataset}.report.json').read_text())
        results[name][dataset]={k:r[k] for k in ('examples','valid_tokens','valid_token_accuracy','exact_sequence_matches','mean_character_similarity','input_sha256')}
    val=[json.loads(x) for x in (p/name/'logs/validation.jsonl').read_text().splitlines() if x.strip()]
    results[name]['validation']=val[-1]
    train=[json.loads(x) for x in (p/name/'logs/train.jsonl').read_text().splitlines() if x.strip()]
    speeds=[r['examples_per_second'] for r in train if 'examples_per_second' in r]
    results[name]['training_median_examples_per_second']=statistics.median(speeds) if speeds else None
    state=torch.load(p/name/'checkpoints/step-00001000.pt',map_location='cpu',weights_only=False)['model']
    levels={}
    for level in (0,1,32,63):
        count_keys=[k for k in state if k.endswith(f'ema_cluster_size_{level}')]
        weight_keys=[k for k in state if k.endswith(f'embeddings.{level}.weight')]
        if len(count_keys)!=1 or len(weight_keys)!=1: raise SystemExit(f'Unexpected quantizer state: {name} level {level}')
        counts=state[count_keys[0]].float(); norms=state[weight_keys[0]].float().norm(dim=-1)
        levels[str(level)]={'count_below_001':int((counts<.01).sum()),'total_codes':counts.numel(),
                            'median_norm':float(norms.median()),'max_norm':float(norms.max())}
    results[name]['ema_diagnostics']=levels
for dataset in ('methods','external'):
    if results['legacy'][dataset]['input_sha256']!=results['fixed'][dataset]['input_sha256']: raise SystemExit('Evaluation data differs')
report={'results':results,'scope':'Fresh matched 1k codec training runs; same config except quantizer EMA initial counts 0 vs 1, following upstream PR 20.',
        'limitations':'One seed, 1k early screen and reused evaluation sets. GPU nondeterminism may affect comparison. No new independent evaluation, compilation, generator or 5k conclusion.'}
with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
print(f'Batch complete: {out}')
PY
