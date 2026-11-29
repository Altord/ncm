#!/usr/bin/env bash
# Prepared known-input development screen; launch only on user signal.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
DEV="$BASE/codec-frozen-confirmation"
PREV="$BASE/codec-latent-rate-batch"
OUT="$BASE/codec-latent-384-batch"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
for f in "$MODEL/config.yaml" "$CODEC" "$DEV/methods.jsonl" "$DEV/baseline.jsonl" "$DEV/baseline.report.json" "$DEV/latent128.jsonl" "$DEV/latent128.report.json" "$DEV/latent512.jsonl" "$DEV/latent512.report.json" "$PREV/summary.json" "$PREV/rate01.jsonl" "$PREV/rate02.jsonl"; do
  [ -f "$f" ] || { echo "Missing input: $f" >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then echo 'Trainer already running.' >&2; exit 1; fi
.venv/bin/python - "$DEV" "$CODEC" "$PREV" <<'PY'
import hashlib, json, sys
from pathlib import Path
dev, codec, prev = map(Path, sys.argv[1:])
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
source, checkpoint = sha(dev / 'methods.jsonl'), sha(codec)
baseline = json.loads((dev / 'baseline.report.json').read_text())
if baseline['input_sha256'] != source or Path(baseline['checkpoint']).resolve() != codec.resolve():
    raise SystemExit('Baseline provenance mismatch')
for report_path in (dev/'latent128.report.json', dev/'latent512.report.json', prev/'rate01.report.json', prev/'rate02.report.json'):
    report = json.loads(report_path.read_text())
    if report['input_sha256'] != source or report['codec_sha256'] != checkpoint:
        raise SystemExit(f'Provenance mismatch: {report_path}')
print('Input and reference provenance verified.')
PY
for spec in rate01:.1 rate02:.2; do
  IFS=: read -r name rate <<< "$spec"
  marker="$OUT/$name.done"
  if [ -f "$marker" ]; then sha256sum -c "$marker" >/dev/null || { echo "Digest mismatch: $name" >&2; exit 1; }; echo "Reusing $name"; continue; fi
  for file in "$OUT/$name.jsonl" "$OUT/$name.report.json"; do [ ! -e "$file" ] || { echo "Partial output exists: $file" >&2; exit 1; }; done
  stage=$name; echo "Starting $name"
  if timeout 2400 .venv/bin/python -m evaluation.codec_latent_search \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$DEV/methods.jsonl" \
    --baseline "$DEV/baseline.jsonl" --initial-search "$DEV/latent128.jsonl" \
    --output "$OUT/$name.jsonl" --steps 384 --lr "$rate" --device cuda >"$OUT/$name.log" 2>&1; then :; else
    code=$?; tail -n 20 "$OUT/$name.log" >&2; exit "$code"
  fi
  sha256sum "$OUT/$name.jsonl" "$OUT/$name.report.json" >"$marker.tmp"; mv "$marker.tmp" "$marker"
  echo "Finished $name"
done
stage=summary
.venv/bin/python - "$OUT" "$PREV" "$DEV" <<'PY'
import json, sys
from pathlib import Path
out, prev, dev = map(Path, sys.argv[1:]); path = out / 'summary.json'
if path.exists(): print(f'Preserving {path}'); raise SystemExit(0)
files = {'rate01_256':prev/'rate01', 'rate02_256':prev/'rate02', 'rate01_384':out/'rate01', 'rate02_384':out/'rate02', 'rate005_512':dev/'latent512'}
def read_rows(p):
    rows = [json.loads(line) for line in p.with_suffix('.jsonl').read_text().splitlines() if line.strip()]
    d = {r['id']: r for r in rows}
    if not rows or len(rows) != len(d): raise SystemExit(f'Duplicate or missing rows: {p}')
    return d
rows = {key:read_rows(p) for key,p in files.items()}
reference = rows['rate005_512']
if any(r.keys() != reference.keys() for r in rows.values()): raise SystemExit('IDs differ')
results = {}
for name, file in files.items():
    r = json.loads(file.with_suffix('.report.json').read_text()); selected = rows[name]
    results[name] = {'steps':r['steps'], 'learning_rate':r['lr'], 'exact':r['selected_exact'],
                     'token_errors':r['selected_token_errors'], 'attempts':r['attempts'], 'stage_seconds':r['seconds'],
                     'only_candidate_exact':sum(v['selected_exact'] and not reference[k]['selected_exact'] for k,v in selected.items()),
                     'only_reference_exact':sum(reference[k]['selected_exact'] and not v['selected_exact'] for k,v in selected.items())}
summary = {'results':results, 'scope':'Known-input latent optimization on reused 54 development methods; original tokens select indices.',
           'limitations':'Reuses saved initial streams; stage seconds exclude preceding stages and model loading. Separate runs may differ numerically. No independent confirmation, compile, behavior, generator or new packed-size test.'}
with path.open('x', encoding='utf-8') as f: json.dump(summary, f, indent=2); f.write('\n')
print(f'Batch complete: {path}')
PY
