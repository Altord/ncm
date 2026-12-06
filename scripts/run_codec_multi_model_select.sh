#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-multi-model-select"
OLD="$BASE/codec-diverse-longer-training/baseline"
RUN="$BASE/codec-broader-data-matched-batch"
CONFIG="$BASE/codec-diverse-data-5k/config.yaml"
C0="$BASE/codec-diverse-data-5k/checkpoints/step-00005000.pt"
C1="$RUN/control/checkpoints/step-00007500.pt"
C2="$RUN/broader/checkpoints/step-00007500.pt"
mkdir -p "$OUT"
for name in new40 external project60 methods; do for suffix in nms encoded.jsonl encoded.report.json gpu.jsonl gpu.report.json cpu.jsonl cpu.report.json; do
  [ ! -e "$OUT/$name.$suffix" ] || { echo "Existing output: $OUT/$name.$suffix" >&2; exit 1; }
done; done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_latent_adapter)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for spec in \
  "new40:$BASE/codec-new-project-confirmation-2026-12-04/methods.jsonl" \
  "external:$BASE/codec-external-methods/methods.jsonl" \
  "project60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl" \
  "methods:$BASE/codec-method-boundary-rare-repeat/heldout-methods.jsonl"; do
  name=${spec%%:*}; input=${spec#*:}; stage="$name selection"
  timeout 3600 .venv/bin/python -m evaluation.codec_multi_model_select --mode encode --config "$CONFIG" \
    --checkpoint "$C0" --checkpoint "$C1" --checkpoint "$C2" --input "$input" \
    --reference "$OLD/$name.jsonl" --reference "$RUN/control/$name.jsonl" --reference "$RUN/broader/$name.jsonl" \
    --archive "$OUT/$name.nms" --output "$OUT/$name.encoded.jsonl" --batch-size 4
  for device in cuda cpu; do
    stage="$name $device decode"; dest=gpu; [ "$device" != cpu ] || dest=cpu
    timeout 3600 .venv/bin/python -m evaluation.codec_multi_model_select --mode decode --device "$device" --config "$CONFIG" \
      --checkpoint "$C0" --checkpoint "$C1" --checkpoint "$C2" --archive "$OUT/$name.nms" --output "$OUT/$name.$dest.jsonl"
  done
  stage="$name offline comparison"
  .venv/bin/python - "$input" "$OUT/$name.encoded.jsonl" "$OUT/$name.gpu.jsonl" "$OUT/$name.cpu.jsonl" <<'PY'
import json,sys
from pathlib import Path
def read(path): return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
source,chosen,gpu,cpu=map(read,sys.argv[1:])
if not (len(source)==len(chosen)==len(gpu)==len(cpu)): raise SystemExit('Record counts differ')
if any(s['id']!=r['id'] or g['index']!=i or c['index']!=i or g['model']!=r['model'] or c['model']!=r['model'] or g['text']!=r['selected'] or c['text']!=g['text']
       for i,(s,r,g,c) in enumerate(zip(source,chosen,gpu,cpu))): raise SystemExit('Decoded outputs differ')
print(f'Fresh GPU and CPU reproduced {len(gpu)}/{len(source)} selected outputs; {sum(s["target"]==g["text"] for s,g in zip(source,gpu))} match source exactly.')
PY
done
