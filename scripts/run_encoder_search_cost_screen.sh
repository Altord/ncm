#!/usr/bin/env bash
# Prepared comparison; launch only after the user gives the go-ahead.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
DEV="$BASE/codec-frozen-confirmation"
PREV="$BASE/codec-encoder-search-batch-v1"
MARGIN="$BASE/codec-encoder-code-margin-screen"
OUT="$BASE/codec-encoder-search-cost-screen"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'An existing trainer is running; stopping.' >&2; exit 1
fi
for f in "$MODEL/config.yaml" "$DEV/methods.jsonl" "$BASE/codec-deterministic-decoder-control/decoder.pt" "$PREV/aligned05.pt" "$MARGIN/margin5.pt"; do
  [ -f "$f" ] || { echo "Missing input: $f" >&2; exit 1; }
done
.venv/bin/python - "$DEV/methods.jsonl" "$BASE/codec-deterministic-decoder-control/decoder.pt" "$PREV/aligned05.pt" "$MARGIN/margin5.pt" <<'PY'
import hashlib, json, sys
from pathlib import Path
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
dev, baseline, *candidates = sys.argv[1:]
for candidate in candidates:
    report = json.loads(Path(candidate).with_suffix('.report.json').read_text())
    if report['output_sha256'] != sha(candidate) or report['base_sha256'] != sha(baseline) or report['validation_sha256'] != sha(dev):
        raise SystemExit(f'Candidate provenance mismatch: {candidate}')
print('Candidate checkpoints and development data verified.')
PY
run_stage() {
  local name=$1; shift
  local marker="$OUT/$name.done"; local -a outputs=()
  while [ "$#" -gt 0 ] && [ "$1" != -- ]; do outputs+=("$1"); shift; done
  [ "$#" -gt 0 ] || { echo 'Invalid stage' >&2; return 2; }; shift
  if [ -f "$marker" ]; then sha256sum -c "$marker" >/dev/null || { echo "Digest mismatch: $name" >&2; return 1; }; echo "Reusing $name"; return; fi
  for f in "${outputs[@]}"; do [ ! -e "$f" ] || { echo "Partial output exists: $f" >&2; return 1; }; done
  stage=$name; echo "Starting $name"
  if timeout 1800 "$@" >"$OUT/$name.log" 2>&1; then :; else code=$?; tail -n 20 "$OUT/$name.log" >&2; return "$code"; fi
  for f in "${outputs[@]}"; do [ -f "$f" ] || { echo "Missing output: $f" >&2; return 1; }; done
  sha256sum "${outputs[@]}" >"$marker.tmp"; mv "$marker.tmp" "$marker"
  echo "Finished $name"
}
for name in baseline aligned margin; do
  case "$name" in
    baseline) checkpoint="$BASE/codec-deterministic-decoder-control/decoder.pt" ;;
    aligned) checkpoint="$PREV/aligned05.pt" ;;
    margin) checkpoint="$MARGIN/margin5.pt" ;;
  esac
  run_stage "$name-direct" "$OUT/$name-direct.jsonl" "$OUT/$name-direct.report.json" -- \
    .venv/bin/python evaluation/godot_csharp_codec_eval.py --config "$MODEL/config.yaml" --checkpoint "$checkpoint" \
      --input "$DEV/methods.jsonl" --text-key target --code-only --batch-size 8 --exact-residual --measure-packed --output "$OUT/$name-direct.jsonl"
  for budget in 4 16; do
    run_stage "$name-search$budget" "$OUT/$name-search$budget.jsonl" "$OUT/$name-search$budget.report.json" "$OUT/$name-search$budget.codes.pt" -- \
      .venv/bin/python -m evaluation.codec_stochastic_index_search --config "$MODEL/config.yaml" --checkpoint "$checkpoint" \
        --input "$DEV/methods.jsonl" --baseline "$OUT/$name-direct.jsonl" --output "$OUT/$name-search$budget.jsonl" \
        --batch-size 4 --samples "$budget" --temperature .05 --top-k 2 --seed 42 --device cuda
  done
done
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]); out = p / 'summary.json'
if out.exists():
    print(f'Preserving existing summary: {out}')
    raise SystemExit(0)
results = {}
for name in ('baseline', 'aligned', 'margin'):
    direct = json.loads((p / f'{name}-direct.report.json').read_text())
    results[name] = {'direct': {k: direct[k] for k in ('examples', 'valid_tokens', 'valid_token_accuracy', 'exact_sequence_matches', 'elapsed_seconds', 'packed_measurement')}}
    for budget in (4, 16):
        r = json.loads((p / f'{name}-search{budget}.report.json').read_text())
        results[name][f'search{budget}'] = {k: r[k] for k in ('examples', 'baseline_exact', 'selected_exact', 'baseline_token_errors', 'selected_token_errors', 'seconds', 'samples', 'codec_sha256', 'input_sha256')}
summary = {'results': results, 'scope': 'Known-input encoder selects codes using original tokens; three frozen checkpoints and two stochastic budgets on reused development methods.', 'limitations': 'Search times exclude model loading and data preparation; direct timing scope differs. Packed direct size includes exact residual and excludes shared model. No compilation, independent confirmation, generator, behavior, or full-search timing. One seed.'}
with out.open('x', encoding='utf-8') as f:
    json.dump(summary, f, indent=2); f.write('\n')
print(f'Batch complete: {out}')
PY
