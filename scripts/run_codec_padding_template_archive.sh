#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-padding-template-archive"
CHOICES="$BASE/codec-padding-template-text-preserving"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
mkdir -p "$OUT"
for name in methods60 methods54; do for suffix in ntp encoded.jsonl encoded.report.json decoded.jsonl decoded.report.json; do
  [ ! -e "$OUT/$name.$suffix" ] || { echo "Existing output: $OUT/$name.$suffix" >&2; exit 1; }
done; done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_codec_padding_template
.venv/bin/python -m evaluation.test_codec_padding_template_archive
for spec in "methods60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl:$BASE/codec-accelerated-continuation/rate02.jsonl" \
            "methods54:$BASE/codec-frozen-confirmation/methods.jsonl:$BASE/codec-frozen-confirmation/latent512.jsonl"; do
  IFS=: read -r name input search <<< "$spec"; stage="$name encode"
  timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode encode \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$input" --search "$search" \
    --choices "$CHOICES/$name.jsonl" --archive "$OUT/$name.ntp" --output "$OUT/$name.encoded.jsonl"
  stage="$name fresh-process decode"
  timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode decode \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --archive "$OUT/$name.ntp" --output "$OUT/$name.decoded.jsonl"
  stage="$name offline comparison"
  .venv/bin/python - "$input" "$search" "$OUT/$name.decoded.jsonl" <<'PY'
import json,sys
from pathlib import Path
def read(path): return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
source,search,decoded=map(read,sys.argv[1:])
if not (len(source)==len(search)==len(decoded)): raise SystemExit('Record counts differ')
if any(s['id']!=r['id'] or d['index']!=i or d['text']!=r['selected'] for i,(s,r,d) in enumerate(zip(source,search,decoded))):
    raise SystemExit('Decoded text differs from saved full-stream reconstruction')
exact=sum(s['target']==d['text'] for s,d in zip(source,decoded))
print(f'Fresh-process decoder reproduced {len(decoded)}/{len(source)} full-stream outputs; {exact}/{len(source)} match source exactly.')
PY
done
