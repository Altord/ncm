#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-hard-token-decoder-batch"
MODEL="$BASE/codec-diverse-data-5k"
CONTROL="$BASE/codec-deterministic-decoder-control"
mkdir -p "$OUT"
for name in mix01 mix03; do
  [ ! -e "$OUT/$name" ] || { echo "Existing output: $OUT/$name; stopping to preserve it." >&2; exit 1; }
done
[ ! -e "$OUT/summary.json" ] || { echo 'Existing summary.' >&2; exit 1; }
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|finetune_stochastic_codec_decoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_decoder_hard_token_loss
for spec in mix01:.1 mix03:.3; do
  name=${spec%%:*}; mix=${spec#*:}; stage="$name training"; mkdir -p "$OUT/$name"
  timeout 3600 .venv/bin/python -m training.finetune_stochastic_codec_decoder \
    --config "$MODEL/config.yaml" --checkpoint "$MODEL/checkpoints/step-00005000.pt" \
    --output "$OUT/$name/decoder.pt" --steps 1000 --validate-every 250 --batch-size 8 --lr 0.00001 \
    --deterministic-only --hard-token-mix "$mix" --hard-token-k 2 --device cuda
  for set in methods external project60; do
    case "$set" in
      methods) input="$BASE/codec-method-boundary-rare-repeat/heldout-methods.jsonl"; reference="$CONTROL/methods.jsonl";;
      external) input="$BASE/codec-external-methods/methods.jsonl"; reference="$CONTROL/external.jsonl";;
      project60) input="$BASE/codec-accelerated-fresh-confirmation/methods.jsonl"; reference="$BASE/codec-accelerated-fresh-confirmation/baseline.jsonl";;
    esac
    stage="$name $set evaluation"
    timeout 1800 .venv/bin/python evaluation/godot_csharp_codec_eval.py --config "$MODEL/config.yaml" \
      --checkpoint "$OUT/$name/decoder.pt" --input "$input" --text-key target --code-only \
      --batch-size 16 --output "$OUT/$name/$set.jsonl"
    .venv/bin/python evaluation/compare_codec_pairs.py --reference "$reference" --candidate "$OUT/$name/$set.jsonl"
  done
done
stage=summary
.venv/bin/python - "$OUT" "$CONTROL" "$BASE/codec-accelerated-fresh-confirmation" <<'PY'
import json,sys,torch
from pathlib import Path
out,control,project=map(Path,sys.argv[1:]); results={}
for name in ('mix01','mix03'):
    run=out/name; ckpt=torch.load(run/'decoder.pt',map_location='cpu',weights_only=False)
    results[name]={'selected_step':ckpt['step'],'training':ckpt['training'],'sets':{}}
    for group in ('methods','external','project60'):
        ref=project/'baseline.report.json' if group=='project60' else control/f'{group}.report.json'
        before=json.loads(ref.read_text()); after=json.loads((run/f'{group}.report.json').read_text())
        if before['input_sha256']!=after['input_sha256'] or before['examples']!=after['examples']: raise SystemExit(f'Input mismatch: {name}/{group}')
        results[name]['sets'][group]={'examples':after['examples'],'control_exact':before['exact_sequence_matches'],
          'candidate_exact':after['exact_sequence_matches'],'control_token_accuracy':before['valid_token_accuracy'],
          'candidate_token_accuracy':after['valid_token_accuracy']}
result={'results':results,'scope':'Matched decoder-only fine-tuning with frozen encoder and 64 VQ levels; hardest-two valid-token loss blended with mean CE. Saved deterministic decoder is the control.',
        'limitations':'The control was trained separately. Model selection uses reused validation accuracy; all three evaluation sets were previously inspected. No generation, compilation, behavioral test, or fresh holdout.'}
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
PY
