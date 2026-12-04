#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
SOURCE="$BASE/codec-diverse-data-5k"
OUT="$BASE/codec-diverse-longer-training"
START="$SOURCE/checkpoints/step-00005000.pt"
mkdir -p "$OUT"
for name in step10 step15 baseline summary.json; do
  [ ! -e "$OUT/$name" ] || { echo "Existing output: $OUT/$name; stopping to preserve it." >&2; exit 1; }
done
for f in "$SOURCE/config.yaml" "$START" \
  "$BASE/codec-method-boundary-rare-repeat/heldout-methods.jsonl" "$BASE/codec-external-methods/methods.jsonl" \
  "$BASE/codec-accelerated-fresh-confirmation/methods.jsonl" "$BASE/codec-new-project-confirmation-2026-12-04/methods.jsonl"; do
  [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_latent_adapter|finetune_stochastic_codec_decoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python - "$SOURCE/config.yaml" "$START" "$OUT" <<'PY'
import json,sys,torch
from pathlib import Path
from omegaconf import OmegaConf
from training.data import sha256_file
config,checkpoint,out=sys.argv[1:]; cfg=OmegaConf.load(config); OmegaConf.resolve(cfg)
state=torch.load(checkpoint,map_location='cpu',weights_only=False)
if int(state.get('step',-1))!=4999 or 'optimizer' not in state or 'rng' not in state:
    raise SystemExit('Unexpected starting step or missing optimizer/RNG state')
if int(cfg.train.max_steps)!=30000: raise SystemExit('Unexpected learning-rate schedule horizon')
cache=json.loads((Path(cfg.data.cache_dir)/'manifest.json').read_text())
if cache['source_sha256']!=sha256_file(cfg.data.input): raise SystemExit('Training cache does not match source')
for name in ('step10','step15'):
    run=OmegaConf.create(OmegaConf.to_container(cfg,resolve=True)); root=str(Path(out)/name)
    run.train.run_dir=root; run.train.artifact_dir=root+'/artifact'; run.train.eval_every=2500; run.train.save_every=2500
    Path(root).mkdir(parents=True,exist_ok=False); OmegaConf.save(run,root+'/config.yaml')
Path(out,'baseline').mkdir(exist_ok=False)
print('Continuing 5k -> 10k -> 15k on existing training data with 30k schedule, optimizer and RNG. Data-loader order restarts at each resume.',flush=True)
PY
evaluate() {
  local root="$1" checkpoint="$2" name input
  for spec in \
    "methods:$BASE/codec-method-boundary-rare-repeat/heldout-methods.jsonl" \
    "external:$BASE/codec-external-methods/methods.jsonl" \
    "project60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl" \
    "new40:$BASE/codec-new-project-confirmation-2026-12-04/methods.jsonl"; do
    name=${spec%%:*}; input=${spec#*:}; stage="$root $name evaluation"
    timeout 1800 .venv/bin/python evaluation/godot_csharp_codec_eval.py --config "$SOURCE/config.yaml" --checkpoint "$checkpoint" \
      --input "$input" --text-key target --code-only --batch-size 8 --output "$root/$name.jsonl"
    if [ "$root" != "$OUT/baseline" ]; then
      .venv/bin/python evaluation/compare_codec_pairs.py --reference "$OUT/baseline/$name.jsonl" --candidate "$root/$name.jsonl"
    fi
  done
}
stage=baseline
evaluate "$OUT/baseline" "$START"
stage=training10k
timeout 7200 .venv/bin/python -m training.train_tokenizer --config "$OUT/step10/config.yaml" --resume "$START" --stop-after-steps 10000
evaluate "$OUT/step10" "$OUT/step10/checkpoints/step-00010000.pt"
stage=training15k
timeout 7200 .venv/bin/python -m training.train_tokenizer --config "$OUT/step15/config.yaml" --resume "$OUT/step10/checkpoints/step-00010000.pt" --stop-after-steps 15000
evaluate "$OUT/step15" "$OUT/step15/checkpoints/step-00015000.pt"
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,sys,torch
from pathlib import Path
out=Path(sys.argv[1]); result={}
for name,filename,expected in (('step10','step-00010000.pt',9999),('step15','step-00015000.pt',14999)):
    run=out/name; ckpt=torch.load(run/'checkpoints'/filename,map_location='cpu',weights_only=False)
    if int(ckpt.get('step',-1))!=expected: raise SystemExit(f'Unexpected checkpoint step: {name}')
    result[name]={'updates':expected+1,'sets':{}}
    for group in ('methods','external','project60','new40'):
        old=json.loads((out/'baseline'/f'{group}.report.json').read_text()); new=json.loads((run/f'{group}.report.json').read_text())
        if old['input_sha256']!=new['input_sha256'] or old['examples']!=new['examples']: raise SystemExit(f'Input mismatch: {name}/{group}')
        result[name]['sets'][group]={'examples':new['examples'],'baseline_exact':old['exact_sequence_matches'],
          'candidate_exact':new['exact_sequence_matches'],'baseline_token_accuracy':old['valid_token_accuracy'],
          'candidate_token_accuracy':new['valid_token_accuracy']}
summary={'results':result,'scope':'Direct known-input 64-level codec continuations from the same 5k checkpoint; 10k and 15k checkpoints compared with the fixed 5k checkpoint.',
         'limitations':'One training seed, reused evaluation datasets. Data-loader order restarts on each resume; the checkpoints are not independent runs. No new VQ search, grouped-archive measurement, compilation, behavior, generation or untouched holdout.'}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))
PY
