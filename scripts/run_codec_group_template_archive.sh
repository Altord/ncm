#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-group-template-archive"
DIRECT="$BASE/codec-direct-stream-padding-pipeline"
SEARCH="$BASE/codec-levelwise-padding-archive"
CUTS="$BASE/codec-levelwise-padding-screen"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
mkdir -p "$OUT"
for name in direct60 external70 searched60; do for suffix in cuts.jsonl cuts.report.json archive.ntp encoded.jsonl encoded.report.json gpu.jsonl gpu.report.json cpu.jsonl cpu.report.json; do
  [ ! -e "$OUT/$name.$suffix" ] || { echo "Existing output: $OUT/$name.$suffix" >&2; exit 1; }
done; done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|finetune_stochastic_codec_decoder)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -m evaluation.test_codec_group_template
.venv/bin/python -m evaluation.test_codec_padding_template_archive
for spec in \
  "direct60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl:$DIRECT/methods60.direct.jsonl:$DIRECT/methods60.cuts.jsonl:$DIRECT/methods60.archive.ntp" \
  "external70:$BASE/codec-external-methods/methods.jsonl:$DIRECT/external70.direct.jsonl:$DIRECT/external70.cuts.jsonl:$DIRECT/external70.archive.ntp" \
  "searched60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl:$BASE/codec-accelerated-continuation/rate02.jsonl:$CUTS/methods60.jsonl:$SEARCH/methods60.ntp"; do
  IFS=: read -r name input search choices previous <<< "$spec"; stage="$name grouped selection"
  timeout 3600 .venv/bin/python -m evaluation.codec_group_template_screen --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
    --input "$input" --search "$search" --choices "$choices" --archive "$previous" --output "$OUT/$name.cuts.jsonl" --block 32 --batch-size 8
  stage="$name archive"
  timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode encode --grouped \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$input" --search "$search" \
    --choices "$OUT/$name.cuts.jsonl" --archive "$OUT/$name.archive.ntp" --output "$OUT/$name.encoded.jsonl"
  for device in cuda cpu; do
    stage="$name $device decode"; nameout=gpu; [ "$device" != cpu ] || nameout=cpu
    timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode decode --device "$device" \
      --config "$MODEL/config.yaml" --checkpoint "$CODEC" --archive "$OUT/$name.archive.ntp" --output "$OUT/$name.$nameout.jsonl"
  done
  stage="$name offline comparison"
  .venv/bin/python - "$input" "$search" "$OUT/$name.gpu.jsonl" "$OUT/$name.cpu.jsonl" "$OUT/$name.cuts.report.json" "$OUT/$name.archive.ntp" <<'PY'
import json,sys
from pathlib import Path
def read(path): return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
source,search,gpu,cpu=map(read,sys.argv[1:5]); screen=json.loads(Path(sys.argv[5]).read_text())
if not (len(source)==len(search)==len(gpu)==len(cpu)): raise SystemExit('Record counts differ')
if any(s['id']!=r['id'] or g['index']!=i or c['index']!=i or g['text']!=r['selected'] or c['text']!=g['text']
       for i,(s,r,g,c) in enumerate(zip(source,search,gpu,cpu))): raise SystemExit('Decoded outputs differ')
if Path(sys.argv[6]).stat().st_size!=screen['candidate_archive_bytes']: raise SystemExit('Encoded archive size differs from estimate')
exact=sum(s['target']==g['text'] for s,g in zip(source,gpu))
print(f'Fresh GPU and CPU reproduced {len(gpu)}/{len(source)} full-stream outputs; {exact}/{len(source)} match source. Size matches estimate.')
PY
done
