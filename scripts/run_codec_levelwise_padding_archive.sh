#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-levelwise-padding-archive"
CHOICES="$BASE/codec-levelwise-padding-screen"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
mkdir -p "$OUT"
for name in methods60 methods54; do for suffix in ntp encoded.jsonl encoded.report.json decoded.jsonl decoded.report.json cpu.jsonl cpu.report.json; do
  [ ! -e "$OUT/$name.$suffix" ] || { echo "Existing output: $OUT/$name.$suffix" >&2; exit 1; }
done; done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -m evaluation.test_codec_padding_template_archive
.venv/bin/python -m evaluation.test_codec_levelwise_padding
for spec in "methods60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl:$BASE/codec-accelerated-continuation/rate02.jsonl" \
            "methods54:$BASE/codec-frozen-confirmation/methods.jsonl:$BASE/codec-frozen-confirmation/latent512.jsonl"; do
  IFS=: read -r name input search <<< "$spec"; stage="$name encode"
  timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode encode --levelwise \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$input" --search "$search" \
    --choices "$CHOICES/$name.jsonl" --archive "$OUT/$name.ntp" --output "$OUT/$name.encoded.jsonl"
  for device in cuda cpu; do
    stage="$name $device decode"; nameout=decoded; [ "$device" != cpu ] || nameout=cpu
    timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode decode --device "$device" \
      --config "$MODEL/config.yaml" --checkpoint "$CODEC" --archive "$OUT/$name.ntp" --output "$OUT/$name.$nameout.jsonl"
  done
  stage="$name offline comparison"
  .venv/bin/python - "$input" "$search" "$OUT/$name.decoded.jsonl" "$OUT/$name.cpu.jsonl" <<'PY'
import json,sys
from pathlib import Path
def read(path): return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
source,search,gpu,cpu=map(read,sys.argv[1:])
if not (len(source)==len(search)==len(gpu)==len(cpu)): raise SystemExit('Record counts differ')
if any(s['id']!=r['id'] or g['index']!=i or c['index']!=i or g['text']!=r['selected'] or c['text']!=g['text']
       for i,(s,r,g,c) in enumerate(zip(source,search,gpu,cpu))): raise SystemExit('Decoded outputs differ')
exact=sum(s['target']==g['text'] for s,g in zip(source,gpu))
print(f'Fresh GPU and CPU processes reproduced {len(gpu)}/{len(source)} full-stream outputs; {exact}/{len(source)} match source exactly.')
PY
done
