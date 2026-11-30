#!/usr/bin/env bash
# Prepared follow-up on the now-consumed confirmation set.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
SRC="$BASE/codec-accelerated-fresh-confirmation"
OUT="$BASE/codec-accelerated-followup"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
mkdir -p "$OUT"
for f in "$MODEL/config.yaml" "$CODEC" "$SRC/methods.jsonl" "$SRC/accelerated.jsonl" "$SRC/accelerated.report.json" "$SRC/reference.jsonl" "$SRC/reference.report.json" "$SRC/summary.json"; do
  [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
run_stage() {
  local name=$1; shift; local marker="$OUT/$name.done"; local -a outputs=()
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
run_stage diagnostic "$OUT/diagnostic.json" -- .venv/bin/python -m evaluation.diagnose_optimized_codec_failures \
  --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$SRC/methods.jsonl" --search "$SRC/accelerated.jsonl" --output "$OUT/diagnostic.json" --device cuda
for name in accelerated reference; do
  run_stage "pack-$name" "$OUT/$name.ncm" "$OUT/$name.report.json" -- .venv/bin/python -m evaluation.measure_frozen_codec_container \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$SRC/methods.jsonl" --search "$SRC/$name.jsonl" --output "$OUT/$name.ncm" --device cuda
done
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); out=p/'summary.json'
if out.exists(): print(f'Preserving {out}'); raise SystemExit(0)
diag=json.loads((p/'diagnostic.json').read_text())
summary={'diagnostic':{k:diag[k] for k in ('examples','failures','token_errors','methods_by_region','ranks_at_most')},
         'containers':{name:json.loads((p/f'{name}.report.json').read_text()) for name in ('accelerated','reference')},
         'scope':'Known-input searched VQ streams and offline oracle diagnosis on already-consumed project data.',
         'limitations':'True-token ranks and target AST are offline diagnostics, not inference repair. No generation, behavior, new independent evaluation or proof of lossless results.'}
with out.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
print(f'Batch complete: {out}')
PY
