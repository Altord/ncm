#!/usr/bin/env bash
# Precommitted fresh-project comparison; launch only on user signal.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-accelerated-fresh-confirmation"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
REF="$BASE/bf16-aot-64level-encoder8-nodrop-width192-rare2-5k"
WIDE="$BASE/codec-width256-encoder8-rare2-5k"
METHODS=data/mycode/godot-csharp-method-pairs-ctx256-prompt64
ROOT="$OUT/projects"
for f in "$MODEL/config.yaml" "$CODEC" "$REF/config.yaml" "$WIDE/config.yaml" "$METHODS/train.jsonl" "$METHODS/validation.jsonl" "$BASE/codec-frozen-confirmation/methods.jsonl"; do
  [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
if [ -e "$ROOT" ] || [ -e "$OUT/methods.jsonl" ]; then echo "Existing output in $OUT; preserve and inspect." >&2; exit 1; fi
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then echo 'Trainer already running.' >&2; exit 1; fi
mkdir -p "$ROOT"
stage=dataset
fetch_repo() {
  local path="$ROOT/$1" url="$2" commit="$3"
  mkdir -p "$path"; git -C "$path" init -q; git -C "$path" remote add origin "$url"
  git -C "$path" -c protocol.version=2 fetch --depth 1 origin "$commit" || git -C "$path" -c protocol.version=2 fetch --depth 1 origin HEAD
  [ "$(git -C "$path" rev-parse FETCH_HEAD)" = "$commit" ] || { echo "Pinned revision unavailable: $path" >&2; exit 1; }
  git -C "$path" sparse-checkout init --no-cone
  git -C "$path" sparse-checkout set --no-cone '/*.cs' '**/*.cs' '/LICENSE*' '/README*'
  git -C "$path" checkout --detach FETCH_HEAD
}
fetch_repo null https://github.com/nick-shimpo/null-and-void.git 7838410cdc84d99fa76f73f3613b8e57edba9fca
fetch_repo isolith https://github.com/ewanc26/isolith.git 1c52cdedfcaebd93255d7df36e8eeb2cd7bf4863
fetch_repo wfc https://github.com/Mehdi-Saleh/Godot-WFC-Csharp.git 32cfd64abed21e4669411c005826f6d484be3116
.venv/bin/python -m evaluation.build_fresh_codec_methods --root "$ROOT" --reference-config "$REF/config.yaml" --comparison-config "$WIDE/config.yaml" \
 --method-train "$METHODS/train.jsonl" --method-validation "$METHODS/validation.jsonl" --stress examples/godot_csharp_generator_pilot/codec_compile_stress.jsonl \
 --extra-protected "$BASE/codec-external-methods/methods.jsonl" --extra-protected "$BASE/codec-fresh-godot-holdout/methods.jsonl" \
 --extra-protected "$BASE/codec-diverse-5k-fresh-holdout/methods.jsonl" --extra-protected "$BASE/codec-diverse-training-data/methods.jsonl" \
 --extra-protected "$BASE/codec-frozen-confirmation/methods.jsonl" --max-per-repository 20 --max-per-file 3 --output "$OUT/methods.jsonl"
INPUT="$OUT/methods.jsonl"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
SECONDS=0
stage=baseline
.venv/bin/python evaluation/godot_csharp_codec_eval.py --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$INPUT" --text-key target --code-only --batch-size 8 --exact-residual --measure-packed --output "$OUT/baseline.jsonl"
stage=stochastic
.venv/bin/python -m evaluation.codec_stochastic_index_search --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$INPUT" --baseline "$OUT/baseline.jsonl" --output "$OUT/stochastic.jsonl" --batch-size 4 --samples 16 --temperature .05 --top-k 2 --seed 42 --device cuda
stage=offsets
.venv/bin/python -m evaluation.codec_prefix_offset_search --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$INPUT" --baseline "$OUT/baseline.jsonl" --output "$OUT/offsets.jsonl" --offsets 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --device cuda
stage=combine
.venv/bin/python -m evaluation.combine_codec_encoder_search --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$INPUT" --first "$OUT/stochastic.jsonl" --second "$OUT/offsets.jsonl" --output "$OUT/combined.jsonl" --device cuda
stage=gradient
.venv/bin/python -m evaluation.codec_index_search --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$INPUT" --baseline "$OUT/baseline.jsonl" --initial-search "$OUT/combined.jsonl" --output "$OUT/gradient.jsonl" --max-examples 100000 --budget 32 --rounds 4 --all-levels --device cuda
for spec in latent64:gradient:64:.01 latent128:latent64:128:.03 accelerated:latent128:384:.2 reference:latent128:512:.05; do
  IFS=: read -r name prior steps lr <<< "$spec"; stage=$name
  .venv/bin/python -m evaluation.codec_latent_search --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$INPUT" --baseline "$OUT/baseline.jsonl" --initial-search "$OUT/$prior.jsonl" --output "$OUT/$name.jsonl" --steps "$steps" --lr "$lr" --device cuda
  echo "Stage $name completed at ${SECONDS}s"
done
stage=verification
for name in accelerated reference; do
  .venv/bin/python -m evaluation.verify_codec_latent_streams --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$INPUT" --search "$OUT/$name.jsonl" --output "$OUT/$name-verification.json" --device cuda
done
stage=compilation
if ! command -v dotnet >/dev/null && [ -x "$HOME/.dotnet/dotnet" ]; then export DOTNET_ROOT="$HOME/.dotnet"; export PATH="$DOTNET_ROOT:$PATH"; fi
if command -v dotnet >/dev/null; then
  .venv/bin/python -m evaluation.compile_frozen_codec_subset --input "$INPUT" --search "$OUT/accelerated.jsonl" --output "$OUT/standalone.jsonl"
else echo 'dotnet SDK unavailable; compilation omitted.'; fi
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); out=p/'summary.json'
def rows(name):
    rs=[json.loads(line) for line in (p/f'{name}.jsonl').read_text().splitlines() if line.strip()]
    d={r['id']:r for r in rs}
    if not rs or len(rs)!=len(d): raise SystemExit(f'Invalid IDs: {name}')
    return d
a,b=rows('accelerated'),rows('reference')
if a.keys()!=b.keys(): raise SystemExit('Result IDs differ')
reports={n:json.loads((p/f'{n}.report.json').read_text()) for n in ('baseline','accelerated','reference')}
report={'examples':len(a),'accelerated':reports['accelerated'],'reference':reports['reference'],
        'accelerated_only_exact':sum(r['selected_exact'] and not b[k]['selected_exact'] for k,r in a.items()),
        'reference_only_exact':sum(b[k]['selected_exact'] and not r['selected_exact'] for k,r in a.items()),
        'baseline_packed_measurement':reports['baseline']['packed_measurement'],
        'standalone':json.loads((p/'standalone.report.json').read_text()) if (p/'standalone.report.json').exists() else None,
        'scope':'Known-input codec; candidate uses final 384 steps at 0.2, reference final 512 at 0.05; same preceding search and pinned fresh public projects.',
        'limitations':'The original input selects codes; not generation. Lexical screening cannot guarantee semantic independence or unseen pretrained data. Final-stage timing excludes earlier stages and loading. Baseline packed measurement includes residual and is not the searched-stream size. Standalone compiler coverage may be small; compilation does not prove behavior.'}
with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
print(f'Batch complete: {out}')
PY
