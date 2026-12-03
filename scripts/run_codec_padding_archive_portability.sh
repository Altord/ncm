#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
ARCHIVES="$BASE/codec-padding-template-archive"
OUT="$BASE/codec-padding-archive-portability"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
mkdir -p "$OUT"
[ ! -e "$OUT/summary.json" ] || { echo 'Existing summary; stopping to preserve it.' >&2; exit 1; }
for name in methods60 methods54; do for suffix in cpu.jsonl cpu.report.json cpu.log cpu.status compression.json; do
  [ ! -e "$OUT/$name.$suffix" ] || { echo "Existing output: $OUT/$name.$suffix" >&2; exit 1; }
done; done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for name in methods60 methods54; do
  stage="$name compression"
  timeout 900 .venv/bin/python -m evaluation.benchmark_vq_archive_compression --archive "$ARCHIVES/$name.ntp" --output "$OUT/$name.compression.json"
  stage="$name CPU decode"
  if timeout 900 .venv/bin/python -m evaluation.codec_padding_template_archive --mode decode --device cpu \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --archive "$ARCHIVES/$name.ntp" --output "$OUT/$name.cpu.jsonl" >"$OUT/$name.cpu.log" 2>&1; then
    echo 0 >"$OUT/$name.cpu.status"; echo "$name CPU decode passed"
  else
    status=$?; echo "$status" >"$OUT/$name.cpu.status"; echo "$name CPU decode failed (exit $status); see log"
  fi
done
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); result={}
for name in ('methods60','methods54'):
    code=int((root/f'{name}.cpu.status').read_text()); log=(root/f'{name}.cpu.log').read_text(errors='replace')
    report=root/f'{name}.cpu.report.json'
    result[name]={'cpu_exit_status':code,'checksum_mismatch':'checksum mismatch' in log,
                  'cpu_report':json.loads(report.read_text()) if report.exists() else None,
                  'cpu_error_tail':log.splitlines()[-4:] if code else [],
                  'compression':json.loads((root/f'{name}.compression.json').read_text())}
(root/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
PY
