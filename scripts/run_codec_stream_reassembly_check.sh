#!/usr/bin/env bash
set -euo pipefail
trap 'ncm_exit_status=$?; printf "\a" || true; exit "$ncm_exit_status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
CONTROL="$BASE/codec-deterministic-decoder-control"
SEARCH="$BASE/codec-latent-search-deep-stress/stress.jsonl"
INPUT=examples/godot_csharp_generator_pilot/codec_compile_stress.jsonl
OUT="$BASE/codec-known-streams-reassembly"
for f in "$MODEL/config.yaml" "$CONTROL/decoder.pt" "$SEARCH" "${SEARCH%.jsonl}.report.json" "$INPUT"; do
 [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
for f in "$OUT/streams.ncm" "$OUT/streams.report.json" "$OUT/decoded.txt" "$OUT/verification.json"; do
 [ ! -e "$f" ] || { echo "Existing output: $f; stopping to preserve it." >&2; exit 1; }
done
mkdir -p "$OUT"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
.venv/bin/python -m evaluation.measure_frozen_codec_container --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$INPUT" --search "$SEARCH" --output "$OUT/streams.ncm" --device cuda
.venv/bin/python -m evaluation.decode_experimental_codec_container --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$OUT/streams.ncm" --output "$OUT/decoded.txt" --device cuda
.venv/bin/python - "$INPUT" "$OUT/decoded.txt" "$OUT/verification.json" <<'PY'
import hashlib,json,sys
from pathlib import Path
rows=[json.loads(s) for s in Path(sys.argv[1]).read_text(encoding='utf-8').splitlines() if s.strip()]
expected=''.join(r['target'] for r in rows).encode('utf-8'); actual=Path(sys.argv[2]).read_bytes()
report={'chunks':len(rows),'expected_bytes':len(expected),'decoded_bytes':len(actual),
        'expected_sha256':hashlib.sha256(expected).hexdigest(),'decoded_sha256':hashlib.sha256(actual).hexdigest(),
        'byte_exact':expected==actual,'scope':'Decode and concatenate independently saved known-input VQ streams; original used only for offline comparison.',
        'limitations':'Previously optimized stress snippets, not proof that arbitrary long-file chunking is lossless.'}
with Path(sys.argv[3]).open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
print(json.dumps(report,indent=2),flush=True)
if expected!=actual: raise SystemExit('Concatenated stream decode differs')
PY
