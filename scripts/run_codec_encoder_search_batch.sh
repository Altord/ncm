#!/usr/bin/env bash
# Controlled known-input codec study. No experiment starts until this script is invoked.
set -euo pipefail
stage=preflight
trap 'ncm_exit_status=$?; if [ "$ncm_exit_status" -ne 0 ]; then echo "Batch stopped at stage: $stage (exit $ncm_exit_status). Existing files are preserved." >&2; fi; printf "\a" || true; exit "$ncm_exit_status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
CONTROL="$BASE/codec-deterministic-decoder-control/decoder.pt"
DEV="$BASE/codec-frozen-confirmation"
OUT="${NCM_BATCH_OUT:-$BASE/codec-encoder-search-batch-v1}"
LIMIT="${NCM_MAX_STAGE_SECONDS:-1800}"
[[ "$LIMIT" =~ ^[0-9]+$ ]] && [ "$LIMIT" -ge 60 ] || { echo 'NCM_MAX_STAGE_SECONDS must be at least 60.' >&2; exit 2; }
for f in "$MODEL/config.yaml" "$CONTROL" "$DEV/methods.jsonl" "$DEV/latent512.jsonl" "$DEV/latent512.report.json"; do
 [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|finetune_stochastic_codec_decoder|train_searched_code_encoder)' >/dev/null; then
 echo 'A GPU trainer is already running; stopping.' >&2; exit 1
fi
mkdir -p "$OUT"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 PYTHONUNBUFFERED=1
.venv/bin/python -m evaluation.test_select_searched_encoder_candidate
.venv/bin/python -m evaluation.test_searched_encoder_gradients
.venv/bin/python evaluation/test_codec_index_search.py
.venv/bin/python - "$MODEL/config.yaml" "$CONTROL" "$DEV/methods.jsonl" "$DEV/latent512.jsonl" "$OUT/plan.json" <<'PY'
import json,subprocess,sys
from pathlib import Path
import torch
from training.data import sha256_file
cfg,ckpt,dev,search,path=sys.argv[1:]
if not torch.cuda.is_available(): raise SystemExit('GPU unavailable')
free,total=torch.cuda.mem_get_info()
if free<4*1024**3: raise SystemExit('Less than 4 GiB GPU memory free')
if sha256_file(ckpt)!='8dea692d4858554272473a3bbbb6d46df027170f416b5b632424cd5b32f95f6a': raise SystemExit('Base codec checkpoint differs')
plan={'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'config_sha256':sha256_file(cfg),'checkpoint_sha256':sha256_file(ckpt),'development_sha256':sha256_file(dev),'optimized_sha256':sha256_file(search),
      'training_examples':512,'teacher_stochastic_proposals':4,'teacher_temperature':.05,'teacher_top_k':2,
      'teacher_gradient_levels':'all','teacher_gradient_budget':16,'teacher_gradient_rounds':2,
      'encoder_steps':500,'encoder_batch_size':8,'encoder_lr':1e-5,'seed':42,'alignment_weights':[0,.1,.5],
      'promotion':'Control needs >=2 additional exact methods vs frozen baseline, no token regression. Aligned candidate needs >=2 exact vs both baseline and control, no token regression against either.',
      'confirmation':'Three separately pinned public C# projects; only evaluated if a candidate passes the development gate.',
      'scope':'Known-input codec research; no generator performance claim. Development checkpoint and promotion share the 54-method set.'}
out=Path(path)
if out.exists():
 if json.loads(out.read_text())!=plan: raise SystemExit('Existing plan differs; use a new output directory')
else:
 with out.open('x',encoding='utf-8') as f: json.dump(plan,f,indent=2); f.write('\n')
print(json.dumps({'plan':str(out),'gpu_free_gib':free/1024**3,'gpu_total_gib':total/1024**3}),flush=True)
PY
# Each completed stage records SHA-256 hashes. Partial stages are never overwritten.
run_stage() {
 local name="$1"; shift; local -a outputs=()
 while [ "$#" -gt 0 ] && [ "$1" != -- ]; do outputs+=("$1"); shift; done
 [ "$#" -gt 0 ] && shift || { echo 'Invalid stage declaration' >&2; return 2; }
 local marker="$OUT/$name.done" f
 if [ -f "$marker" ]; then sha256sum -c "$marker" >/dev/null || { echo "Stage digest mismatch: $name" >&2; return 1; }; echo "Reusing verified stage: $name"; return; fi
 for f in "${outputs[@]}"; do [ ! -e "$f" ] || { echo "Partial output exists: $f; preserve and inspect it." >&2; return 1; }; done
 stage="$name"; echo "Starting: $name"
 if timeout --signal=TERM "$LIMIT" "$@" >>"$OUT/$name.log" 2>&1; then :; else
  code=$?; echo "Stage failed: $name (exit $code), see $OUT/$name.log" >&2; tail -n 20 "$OUT/$name.log" >&2; return "$code"
 fi
 for f in "${outputs[@]}"; do [ -f "$f" ] || { echo "Missing stage output: $f" >&2; return 1; }; done
 sha256sum "${outputs[@]}" >"$marker.tmp"; mv "$marker.tmp" "$marker"
 echo "Finished: $name"
}
run_stage diagnostic "$OUT/diagnostic.json" -- .venv/bin/python -m evaluation.diagnose_optimized_codec_failures \
 --config "$MODEL/config.yaml" --checkpoint "$CONTROL" --input "$DEV/methods.jsonl" --search "$DEV/latent512.jsonl" --output "$OUT/diagnostic.json" --device cuda
run_stage training_subset "$OUT/train.jsonl" "$OUT/train.manifest.json" -- .venv/bin/python -m evaluation.prepare_encoder_search_training \
 --config "$MODEL/config.yaml" --output "$OUT/train.jsonl" --limit 512
run_stage teacher_baseline "$OUT/train-baseline.jsonl" "$OUT/train-baseline.report.json" -- .venv/bin/python evaluation/godot_csharp_codec_eval.py \
 --config "$MODEL/config.yaml" --checkpoint "$CONTROL" --input "$OUT/train.jsonl" --text-key target --batch-size 8 --output "$OUT/train-baseline.jsonl"
run_stage teacher_proposals "$OUT/teacher-proposal.jsonl" "$OUT/teacher-proposal.report.json" "$OUT/teacher-proposal.codes.pt" -- .venv/bin/python -m evaluation.codec_stochastic_index_search \
 --config "$MODEL/config.yaml" --checkpoint "$CONTROL" --input "$OUT/train.jsonl" --baseline "$OUT/train-baseline.jsonl" --output "$OUT/teacher-proposal.jsonl" \
 --batch-size 4 --samples 4 --temperature .05 --top-k 2 --seed 42 --device cuda
run_stage teacher_refinement "$OUT/teacher-refined.jsonl" "$OUT/teacher-refined.report.json" -- .venv/bin/python -m evaluation.codec_index_search \
 --config "$MODEL/config.yaml" --checkpoint "$CONTROL" --input "$OUT/train.jsonl" --baseline "$OUT/train-baseline.jsonl" \
 --initial-search "$OUT/teacher-proposal.jsonl" --output "$OUT/teacher-refined.jsonl" --max-examples 512 --budget 16 --rounds 2 --all-levels --device cuda
run_stage teacher_export "$OUT/teacher.jsonl" "$OUT/teacher.report.json" "$OUT/teacher.codes.pt" -- .venv/bin/python -m evaluation.export_searched_training_teacher \
 --config "$MODEL/config.yaml" --checkpoint "$CONTROL" --input "$OUT/train.jsonl" --search "$OUT/teacher-refined.jsonl" --output "$OUT/teacher.jsonl" --device cuda
for spec in control:0 aligned01:.1 aligned05:.5; do
 IFS=: read -r name weight <<< "$spec"
 run_stage "train-$name" "$OUT/$name.pt" "$OUT/$name.report.json" -- .venv/bin/python -m training.train_searched_code_encoder \
  --config "$MODEL/config.yaml" --checkpoint "$CONTROL" --train "$OUT/train.jsonl" --teacher "$OUT/teacher.jsonl" --validation "$DEV/methods.jsonl" \
  --output "$OUT/$name.pt" --weight "$weight" --steps 500 --validate-every 250 --batch-size 8 --lr .00001 --seed 42 --device cuda
done
run_stage eval-baseline "$OUT/baseline-dev.jsonl" "$OUT/baseline-dev.report.json" -- .venv/bin/python evaluation/godot_csharp_codec_eval.py \
 --config "$MODEL/config.yaml" --checkpoint "$CONTROL" --input "$DEV/methods.jsonl" --text-key target --code-only \
 --exact-residual --measure-packed --batch-size 8 --output "$OUT/baseline-dev.jsonl"
for name in control aligned01 aligned05; do
 run_stage "eval-$name" "$OUT/$name-dev.jsonl" "$OUT/$name-dev.report.json" -- .venv/bin/python evaluation/godot_csharp_codec_eval.py \
  --config "$MODEL/config.yaml" --checkpoint "$OUT/$name.pt" --input "$DEV/methods.jsonl" --text-key target --code-only \
  --exact-residual --measure-packed --batch-size 8 --output "$OUT/$name-dev.jsonl"
done
run_stage promotion "$OUT/promotion.json" -- .venv/bin/python -m evaluation.select_searched_encoder_candidate --control "$OUT/control.pt" \
 --candidate "$OUT/aligned01.pt" --candidate "$OUT/aligned05.pt" --validation "$DEV/methods.jsonl" --base-checkpoint "$CONTROL" --output "$OUT/promotion.json"
PROMOTED=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["promoted"] or "")' "$OUT/promotion.json")
if [ -n "$PROMOTED" ]; then
 run_stage confirmation "$OUT/confirmation/methods.jsonl" "$OUT/confirmation/methods.manifest.json" "$OUT/confirmation/baseline.report.json" "$OUT/confirmation/candidate.report.json" "$OUT/confirmation/standalone.report.json" -- \
  bash scripts/run_encoder_search_confirmation.sh "$PROMOTED" "$OUT/confirmation"
else
 echo 'No candidate met the predeclared development gate; confirmation remains untouched.'
fi
stage=summary
if [ -f "$OUT/summary.json" ]; then
 .venv/bin/python -m json.tool "$OUT/summary.json" >/dev/null
 echo "Batch already complete: $OUT/summary.json"
 exit 0
fi
.venv/bin/python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); diag=json.loads((root/'diagnostic.json').read_text()); teacher=json.loads((root/'teacher-refined.report.json').read_text()); promotion=json.loads((root/'promotion.json').read_text())
summary={'diagnostic':{k:diag[k] for k in ('examples','failures','token_errors','methods_by_region','ranks_at_most')},
 'teacher':{k:teacher[k] for k in ('examples','baseline_exact','selected_exact','baseline_token_errors','selected_token_errors','seconds')},
 'candidates':{name:json.loads((root/f'{name}.report.json').read_text()) for name in ('control','aligned01','aligned05')},
 'development_cost':{name:{'packed':(r:=json.loads((root/f'{name}-dev.report.json').read_text()))['packed_measurement'],
                           'evaluation_elapsed_seconds':r['elapsed_seconds']} for name in ('baseline','control','aligned01','aligned05')},
 'checkpoint_bytes':{name:(root/f'{name}.pt').stat().st_size for name in ('control','aligned01','aligned05')},
 'promoted':promotion['promoted'],'promotion_rule':promotion['rule'],'confirmation':None,
 'limitations':'Known-input codec only. Dev set reused for checkpoint and promotion. Optional public-project holdout is lexically screened but not guaranteed independent; compilation covers only standalone-compatible originals.'}
if promotion['promoted']:
 c=root/'confirmation'; summary['confirmation']={name:json.loads((c/f'{name}.report.json').read_text()) for name in ('baseline','candidate')}
 summary['confirmation']['standalone']=json.loads((c/'standalone.report.json').read_text())
path=root/'summary.json'
if path.exists(): raise SystemExit('Summary exists; preserve it')
with path.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
print(json.dumps({'summary':str(path),'promoted':summary['promoted'],'diagnostic':summary['diagnostic']},indent=2),flush=True)
PY
echo "Batch complete: $OUT/summary.json"
