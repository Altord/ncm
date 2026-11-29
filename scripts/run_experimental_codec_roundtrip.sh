#!/usr/bin/env bash
# Known-input experiment: one UTF-8 file in, one NCM1 container and decoded file out.
set -euo pipefail
trap 'ncm_exit_status=$?; printf "\a" || true; exit "$ncm_exit_status"' EXIT
cd "$(dirname "$0")/.."
if [ "$#" -ne 2 ]; then echo "Usage: $0 INPUT_UTF8_FILE NEW_OUTPUT_DIRECTORY" >&2; exit 2; fi
INPUT=$(realpath "$1")
OUT="$2"
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
CONTROL="$BASE/codec-deterministic-decoder-control"
for f in "$INPUT" "$MODEL/config.yaml" "$CONTROL/decoder.pt"; do
 [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
[ ! -e "$OUT" ] || { echo "Output already exists: $OUT; stopping to preserve it." >&2; exit 1; }
mkdir -p "$OUT"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.test_codec_roundtrip_chunks
.venv/bin/python -m evaluation.codec_roundtrip_chunks --config "$MODEL/config.yaml" --input "$INPUT" --output "$OUT/chunks.jsonl"
.venv/bin/python evaluation/godot_csharp_codec_eval.py --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$OUT/chunks.jsonl" --text-key target --batch-size 8 --output "$OUT/baseline.jsonl"
.venv/bin/python -m evaluation.codec_stochastic_index_search --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$OUT/chunks.jsonl" --baseline "$OUT/baseline.jsonl" --output "$OUT/stochastic.jsonl" --batch-size 4 --samples 16 --temperature .05 --top-k 2 --seed 42 --device cuda
.venv/bin/python -m evaluation.codec_prefix_offset_search --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$OUT/chunks.jsonl" --baseline "$OUT/baseline.jsonl" --output "$OUT/offsets.jsonl" --offsets 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --device cuda
.venv/bin/python -m evaluation.combine_codec_encoder_search --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$OUT/chunks.jsonl" --first "$OUT/stochastic.jsonl" --second "$OUT/offsets.jsonl" --output "$OUT/combined.jsonl" --device cuda
.venv/bin/python -m evaluation.codec_index_search --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$OUT/chunks.jsonl" --baseline "$OUT/baseline.jsonl" --initial-search "$OUT/combined.jsonl" --output "$OUT/gradient.jsonl" \
 --max-examples 100000 --budget 32 --rounds 4 --all-levels --device cuda
for spec in latent64:gradient:64:.01 latent128:latent64:128:.03 latent512:latent128:512:.05; do
 IFS=: read -r name prior steps lr <<< "$spec"
 .venv/bin/python -m evaluation.codec_latent_search --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
  --input "$OUT/chunks.jsonl" --baseline "$OUT/baseline.jsonl" --initial-search "$OUT/$prior.jsonl" --output "$OUT/$name.jsonl" --steps "$steps" --lr "$lr" --device cuda
done
.venv/bin/python -m evaluation.measure_frozen_codec_container --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$OUT/chunks.jsonl" --search "$OUT/latent512.jsonl" --output "$OUT/streams.ncm" --device cuda
.venv/bin/python -m evaluation.decode_experimental_codec_container --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$OUT/streams.ncm" --output "$OUT/decoded.txt" --device cuda
if cmp -s "$INPUT" "$OUT/decoded.txt"; then
 echo 'Byte-exact round trip verified. Experimental known-input codec; shared model and config required.'
else
 echo 'Round trip is not byte-exact. Outputs preserved for diagnosis; do not treat this container as lossless.' >&2
 exit 1
fi
