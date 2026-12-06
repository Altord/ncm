#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
SOURCE="$BASE/codec-diverse-data-5k"
DATA="$BASE/codec-broader-training-data-2026-12-06"
ROOT=data/external-codec-training-2026-12-06
OUT="$BASE/codec-broader-data-matched-batch"
START="$SOURCE/checkpoints/step-00005000.pt"
REF="$BASE/bf16-aot-64level-encoder8-nodrop-width192-rare2-5k"
WIDE="$BASE/codec-width256-encoder8-rare2-5k"
METHODS=data/mycode/godot-csharp-method-pairs-ctx256-prompt64
mkdir -p "$OUT"
for path in "$ROOT" "$DATA" "$OUT/control" "$OUT/broader" "$OUT/summary.json"; do
  [ ! -e "$path" ] || { echo "Existing output: $path; stopping to preserve it." >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_latent_adapter|finetune_stochastic_codec_decoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_build_fresh_codec_methods_integration
.venv/bin/python -m evaluation.test_merge_codec_training
mkdir -p "$ROOT" "$DATA"
fetch_repo() {
  local name="$1" url="$2" commit="$3" path="$ROOT/$1"
  mkdir -p "$path"; git -C "$path" init -q; git -C "$path" remote add origin "$url"
  git -C "$path" -c protocol.version=2 fetch --depth 1 --filter=blob:none origin HEAD
  [ "$(git -C "$path" rev-parse FETCH_HEAD)" = "$commit" ] || { echo "Remote HEAD changed: $url" >&2; exit 1; }
  git -C "$path" sparse-checkout init --no-cone
  git -C "$path" sparse-checkout set --no-cone '/*.cs' '**/*.cs' '/LICENSE*' '/LICENCE*' '/README*' '/THIRD_PARTY*'
  git -C "$path" checkout --detach FETCH_HEAD
  [ "$(git -C "$path" rev-parse HEAD)" = "$commit" ] || { echo "Unexpected commit: $path" >&2; exit 1; }
}
stage=fetch
fetch_repo starter https://github.com/ckidwell/DMG-Godot-Starter-Template.git 5f0c081d63604bd5e6dcf072bdae7b39a180aedb
fetch_repo terminal https://github.com/MASSHUU12/godot-yat.git a27fc24f34e6cef64fcba0b628c3ef02f136ccfc
fetch_repo converter https://github.com/seb776/CSToGDScript.git 7acd80cec23edbb2ea2fda6fb9105284bdb43066
fetch_repo platformer https://github.com/Xinart/Godot-GDQuest-2D-platform-game-character-course-In-CSharp.git d9109b550a1a6af2e290a044f049c79c64feaa59
fetch_repo visualstudio https://github.com/godotengine/godot-csharp-visualstudio.git 94d71d8addf5da40185ca02da7ff577c957ee2d4
stage=dataset
timeout 1800 .venv/bin/python -m evaluation.build_fresh_codec_methods --root "$ROOT" --reference-config "$REF/config.yaml" --comparison-config "$WIDE/config.yaml" \
  --method-train "$METHODS/train.jsonl" --method-validation "$METHODS/validation.jsonl" --stress examples/godot_csharp_generator_pilot/codec_compile_stress.jsonl \
  --extra-protected "$BASE/codec-external-methods/methods.jsonl" --extra-protected "$BASE/codec-fresh-godot-holdout/methods.jsonl" \
  --extra-protected "$BASE/codec-diverse-5k-fresh-holdout/methods.jsonl" --extra-protected "$BASE/codec-diverse-training-data/methods.jsonl" \
  --extra-protected "$BASE/codec-frozen-confirmation/methods.jsonl" --extra-protected "$BASE/codec-accelerated-fresh-confirmation/methods.jsonl" \
  --extra-protected "$BASE/codec-new-project-confirmation-2026-12-04/methods.jsonl" \
  --max-per-repository 400 --max-per-file 8 --output "$DATA/methods.jsonl"
stage=merge
.venv/bin/python -m training.merge_codec_training --original "$BASE/codec-diverse-training-data/train.jsonl" \
  --supplemental "$DATA/methods.jsonl" --manifest "$DATA/methods.manifest.json" --text-key text --min-supplemental 100 --output "$DATA/train.jsonl"
stage=config
.venv/bin/python - "$SOURCE/config.yaml" "$START" "$DATA" "$OUT" <<'PY'
import json,sys,torch
from pathlib import Path
from omegaconf import OmegaConf
from training.data import sha256_file
config,checkpoint,data,out=sys.argv[1:]; cfg=OmegaConf.load(config); OmegaConf.resolve(cfg)
state=torch.load(checkpoint,map_location='cpu',weights_only=False)
if int(state.get('step',-1))!=4999 or 'optimizer' not in state or 'rng' not in state: raise SystemExit('Unexpected checkpoint')
if int(cfg.train.max_steps)!=30000: raise SystemExit('Unexpected schedule horizon')
manifest=json.loads((Path(data)/'train.manifest.json').read_text())
if manifest['original_sha256']!=sha256_file(cfg.data.input) or manifest['merged_sha256']!=sha256_file(Path(data)/'train.jsonl'):
    raise SystemExit('Merged training provenance differs')
for name in ('control','broader'):
    run=OmegaConf.create(OmegaConf.to_container(cfg,resolve=True)); root=str(Path(out)/name)
    if name=='broader': run.data.input=str(Path(data)/'train.jsonl'); run.data.cache_dir=root+'/cache'
    run.train.run_dir=root; run.train.artifact_dir=root+'/artifact'; run.train.eval_every=1250; run.train.save_every=1250
    Path(root).mkdir(parents=True,exist_ok=False); OmegaConf.save(run,root+'/config.yaml')
print(f"Training records: original={manifest['original_records']}; additional={manifest['supplemental_records']}",flush=True)
print('Matched 5k-to-7.5k continuation; same checkpoint, optimizer, RNG, schedule and architecture; dataset and loader order differ.',flush=True)
PY
stage=prepare-cache
timeout 3600 .venv/bin/python -m training.prepare_data --config "$OUT/broader/config.yaml" --stage tokenizer
for name in control broader; do
  stage="$name training"
  timeout 7200 .venv/bin/python -m training.train_tokenizer --config "$OUT/$name/config.yaml" --resume "$START" --stop-after-steps 7500
  for spec in \
    "methods:$BASE/codec-method-boundary-rare-repeat/heldout-methods.jsonl" \
    "external:$BASE/codec-external-methods/methods.jsonl" \
    "project60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl" \
    "new40:$BASE/codec-new-project-confirmation-2026-12-04/methods.jsonl"; do
    label=${spec%%:*}; input=${spec#*:}; stage="$name $label evaluation"
    timeout 1800 .venv/bin/python evaluation/godot_csharp_codec_eval.py --config "$SOURCE/config.yaml" \
      --checkpoint "$OUT/$name/checkpoints/step-00007500.pt" --input "$input" --text-key target --code-only \
      --batch-size 8 --output "$OUT/$name/$label.jsonl"
  done
done
stage=summary
.venv/bin/python - "$OUT" "$DATA" "$BASE/codec-diverse-longer-training/baseline" <<'PY'
import json,sys,torch
from pathlib import Path
out,data,baseline=map(Path,sys.argv[1:]); results={}
for name in ('control','broader'):
    checkpoint=out/name/'checkpoints/step-00007500.pt'; state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if int(state.get('step',-1))!=7499: raise SystemExit(f'Unexpected checkpoint step: {name}')
    results[name]={}
    for group in ('methods','external','project60','new40'):
        ref=json.loads((baseline/f'{group}.report.json').read_text()); current=json.loads((out/name/f'{group}.report.json').read_text())
        if ref['input_sha256']!=current['input_sha256'] or ref['examples']!=current['examples']: raise SystemExit(f'Input mismatch: {name}/{group}')
        results[name][group]={'examples':current['examples'],'baseline5k_exact':ref['exact_sequence_matches'],
                              'candidate_exact':current['exact_sequence_matches'],'candidate_token_accuracy':current['valid_token_accuracy']}
summary={'results':results,'data_manifest':json.loads((data/'train.manifest.json').read_text()),
         'source_manifest':json.loads((data/'methods.manifest.json').read_text()),
         'scope':'Matched one-seed continuations from 5k to 7.5k: original versus original plus lexically screened project methods.',
         'limitations':'Evaluation sets were previously inspected but screened out of added data. Same starting checkpoint, different dataset size and data-loader order; not independent seeds. Lexical screening misses semantic duplicates. No search, compilation, behavior or generator test.'}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))
PY
