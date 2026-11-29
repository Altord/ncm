#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage; outputs preserved (exit $status)." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
PREV="$BASE/codec-encoder-search-batch-v1"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
DEV="$BASE/codec-frozen-confirmation/methods.jsonl"
OUT="$BASE/codec-encoder-code-margin-screen"
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_teacher_code_margin
for spec in margin1:1 margin5:5; do
  IFS=: read -r name weight <<< "$spec"
  stage="train-$name"
  if [ -e "$OUT/$name.pt" ] || [ -e "$OUT/$name.report.json" ]; then echo "Output exists: $OUT/$name; stopping." >&2; exit 1; fi
  timeout 1800 .venv/bin/python -m training.train_searched_code_encoder \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --train "$PREV/train.jsonl" \
    --teacher "$PREV/teacher.jsonl" --validation "$DEV" --output "$OUT/$name.pt" \
    --objective code_margin --margin-levels 8 --weight "$weight" --steps 500 \
    --validate-every 250 --batch-size 8 --lr .00001 --seed 42 --device cuda
done
stage=promotion
.venv/bin/python -m evaluation.select_searched_encoder_candidate --control "$PREV/control.pt" \
  --candidate "$OUT/margin1.pt" --candidate "$OUT/margin5.pt" --validation "$DEV" \
  --base-checkpoint "$CODEC" --output "$OUT/promotion.json"
PROMOTED=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["promoted"] or "")' "$OUT/promotion.json")
if [ -n "$PROMOTED" ]; then
  stage=confirmation
  bash scripts/run_encoder_search_confirmation.sh "$PROMOTED" "$OUT/confirmation"
else
  echo 'No candidate passed the prespecified gate; reserved confirmation remains untouched.'
fi
echo "Screen complete: $OUT"
