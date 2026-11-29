#!/usr/bin/env bash
# Known-input development screen. Full search reference is already saved.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
DEV="$BASE/codec-frozen-confirmation"
OUT="$BASE/codec-latent-budget-batch"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
for f in "$MODEL/config.yaml" "$CODEC" "$DEV/methods.jsonl" "$DEV/baseline.jsonl" "$DEV/baseline.report.json" "$DEV/gradient.jsonl" "$DEV/gradient.report.json" "$DEV/latent128.jsonl" "$DEV/latent128.report.json" "$DEV/latent512.report.json"; do
  [ -f "$f" ] || { echo "Missing input: $f" >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then echo 'Trainer already running.' >&2; exit 1; fi
.venv/bin/python - "$DEV" "$CODEC" <<'PY'
import hashlib, json, sys
from pathlib import Path
p, codec = map(Path, sys.argv[1:])
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
source = sha(p / 'methods.jsonl'); checkpoint = sha(codec)
baseline = json.loads((p / 'baseline.report.json').read_text())
if baseline['input_sha256'] != source or Path(baseline['checkpoint']).resolve() != codec.resolve():
    raise SystemExit('Baseline provenance mismatch')
for name in ('gradient', 'latent128', 'latent512'):
    report = json.loads((p / f'{name}.report.json').read_text())
    if report['input_sha256'] != source or report['codec_sha256'] != checkpoint:
        raise SystemExit(f'Provenance mismatch: {name}')
print('Source, checkpoint, and reference reports verified.')
PY
for spec in gradient256:gradient:256 latent128_128:latent128:128 latent128_256:latent128:256; do
  IFS=: read -r name initial steps <<< "$spec"
  marker="$OUT/$name.done"
  if [ -f "$marker" ]; then sha256sum -c "$marker" >/dev/null || { echo "Digest mismatch: $name" >&2; exit 1; }; echo "Reusing $name"; continue; fi
  for file in "$OUT/$name.jsonl" "$OUT/$name.report.json"; do [ ! -e "$file" ] || { echo "Partial output exists: $file" >&2; exit 1; }; done
  stage=$name; echo "Starting $name"
  if timeout 2400 .venv/bin/python -m evaluation.codec_latent_search \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$DEV/methods.jsonl" \
    --baseline "$DEV/baseline.jsonl" --initial-search "$DEV/$initial.jsonl" \
    --output "$OUT/$name.jsonl" --steps "$steps" --lr .05 --device cuda >"$OUT/$name.log" 2>&1; then :; else
    code=$?; tail -n 20 "$OUT/$name.log" >&2; exit "$code"
  fi
  sha256sum "$OUT/$name.jsonl" "$OUT/$name.report.json" >"$marker.tmp"; mv "$marker.tmp" "$marker"
  echo "Finished $name"
done
stage=summary
.venv/bin/python - "$OUT" "$DEV" <<'PY'
import json, sys
from pathlib import Path
out, dev = map(Path, sys.argv[1:]); path = out / 'summary.json'
if path.exists(): print(f'Preserving {path}'); raise SystemExit(0)
names = ('gradient256', 'latent128_128', 'latent128_256')
result = {name: json.loads((out / f'{name}.report.json').read_text()) for name in names}
result['saved_512_reference'] = json.loads((dev / 'latent512.report.json').read_text())
report = {'results': result, 'scope': 'Known-input latent optimization on reused 54 development methods; original tokens select indices.',
          'limitations': 'Reuses saved initial streams: preceding stages and model loading are excluded from stage seconds. No independent confirmation, compile, behavior, generator or new packed-size measurement. More steps are a deterministic-prefix comparison in principle; numeric ties may affect selection.'}
with path.open('x', encoding='utf-8') as f: json.dump(report, f, indent=2); f.write('\n')
print(f'Batch complete: {path}')
PY
