#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
OUT="$BASE/vq-rank-archive-screen"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_code_encoder)' >/dev/null; then echo 'Another trainer is running.' >&2; exit 1; fi
.venv/bin/python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4*1024**3, "GPU unavailable or less than 4 GiB free"'
.venv/bin/python -m evaluation.test_vq_rank_archive
for spec in methods54:codec-frozen-confirmation/methods.jsonl:codec-frozen-confirmation/latent512.jsonl projects60:codec-accelerated-fresh-confirmation/methods.jsonl:codec-accelerated-continuation/rate02.jsonl; do
  IFS=: read -r name input search <<< "$spec"; stage=$name
  for suffix in adaptive guarded full zlib report.json; do [ ! -e "$OUT/$name.$suffix" ] || { echo "Existing output: $OUT/$name.$suffix" >&2; exit 1; }; done
  timeout 1800 .venv/bin/python -m evaluation.measure_vq_rank_archive --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
    --input "$BASE/$input" --search "$BASE/$search" --output "$OUT/$name" --top-k 64 --device cuda
done
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); out=p/'summary.json'
if out.exists(): raise SystemExit('Summary exists')
results={n:json.loads((p/f'{n}.report.json').read_text()) for n in ('methods54','projects60')}
with out.open('x',encoding='utf-8') as f: json.dump({'results':results},f,indent=2); f.write('\n')
print(f'Batch complete: {out}')
PY
