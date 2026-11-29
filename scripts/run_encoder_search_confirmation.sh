#!/usr/bin/env bash
set -euo pipefail
trap 'ncm_exit_status=$?; printf "\a" || true; exit "$ncm_exit_status"' EXIT
cd "$(dirname "$0")/.."
if [ "$#" -ne 2 ]; then echo "Usage: $0 PROMOTED_CHECKPOINT NEW_OUTPUT_DIRECTORY" >&2; exit 2; fi
CANDIDATE="$1"; OUT="$2"
BASE=runs/context256-codec-comparison
REF="$BASE/bf16-aot-64level-encoder8-nodrop-width192-rare2-5k"
WIDE="$BASE/codec-width256-encoder8-rare2-5k"
MODEL="$BASE/codec-diverse-data-5k"
CONTROL="$BASE/codec-deterministic-decoder-control/decoder.pt"
METHODS=data/mycode/godot-csharp-method-pairs-ctx256-prompt64
ROOT="$OUT/projects"
for f in "$CANDIDATE" "$CONTROL" "$REF/config.yaml" "$WIDE/config.yaml" "$MODEL/config.yaml" "$METHODS/train.jsonl" "$METHODS/validation.jsonl"; do
 [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
for f in "$ROOT" "$OUT/methods.jsonl" "$OUT/baseline.jsonl" "$OUT/candidate.jsonl"; do
 [ ! -e "$f" ] || { echo "Existing output: $f; stopping to preserve it." >&2; exit 1; }
done
mkdir -p "$ROOT"
fetch_repo() {
 local url="$2" commit="$3" path="$ROOT/$1"
 mkdir -p "$path"; git -C "$path" init -q; git -C "$path" remote add origin "$url"
 git -C "$path" -c protocol.version=2 fetch --depth 1 origin "$commit" || git -C "$path" -c protocol.version=2 fetch --depth 1 origin HEAD
 [ "$(git -C "$path" rev-parse FETCH_HEAD)" = "$commit" ] || { echo "Pinned revision changed: $path" >&2; exit 1; }
 git -C "$path" sparse-checkout init --no-cone
 git -C "$path" sparse-checkout set --no-cone '/*.cs' '**/*.cs' '/LICENSE*' '/README*'
 git -C "$path" checkout --detach FETCH_HEAD
}
fetch_repo null https://github.com/nick-shimpo/null-and-void.git 7838410cdc84d99fa76f73f3613b8e57edba9fca
fetch_repo isolith https://github.com/ewanc26/isolith.git 1c52cdedfcaebd93255d7df36e8eeb2cd7bf4863
fetch_repo wfc https://github.com/Mehdi-Saleh/Godot-WFC-Csharp.git 32cfd64abed21e4669411c005826f6d484be3116
.venv/bin/python -m evaluation.build_fresh_codec_methods --root "$ROOT" --reference-config "$REF/config.yaml" --comparison-config "$WIDE/config.yaml" \
 --method-train "$METHODS/train.jsonl" --method-validation "$METHODS/validation.jsonl" --stress examples/godot_csharp_generator_pilot/codec_compile_stress.jsonl \
 --extra-protected "$BASE/codec-external-methods/methods.jsonl" --extra-protected "$BASE/codec-fresh-godot-holdout/methods.jsonl" \
 --extra-protected "$BASE/codec-diverse-5k-fresh-holdout/methods.jsonl" --extra-protected "$BASE/codec-diverse-training-data/methods.jsonl" \
 --extra-protected "$BASE/codec-frozen-confirmation/methods.jsonl" --max-per-repository 20 --max-per-file 3 --output "$OUT/methods.jsonl"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
for name in baseline candidate; do
 if [ "$name" = baseline ]; then CKPT="$CONTROL"; else CKPT="$CANDIDATE"; fi
 .venv/bin/python evaluation/godot_csharp_codec_eval.py --config "$MODEL/config.yaml" --checkpoint "$CKPT" \
  --input "$OUT/methods.jsonl" --text-key target --code-only --exact-residual --measure-packed --batch-size 8 --output "$OUT/$name.jsonl"
done
.venv/bin/python evaluation/compare_codec_pairs.py --reference "$OUT/baseline.jsonl" --candidate "$OUT/candidate.jsonl"
.venv/bin/python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[json.loads(x) for x in (root/'candidate.jsonl').read_text().splitlines() if x.strip()]
with (root/'candidate-selected.jsonl').open('x',encoding='utf-8') as f:
 for r in rows: f.write(json.dumps({'id':r['id'],'selected':r['reconstructed']},ensure_ascii=False)+'\n')
report=json.loads((root/'candidate.report.json').read_text()); (root/'candidate-selected.report.json').write_text(json.dumps({'input_sha256':report['input_sha256']})+'\n')
PY
if ! command -v dotnet >/dev/null && [ -x "$HOME/.dotnet/dotnet" ]; then export DOTNET_ROOT="$HOME/.dotnet"; export PATH="$DOTNET_ROOT:$PATH"; fi
command -v dotnet >/dev/null || { echo 'dotnet SDK not found.' >&2; exit 1; }
.venv/bin/python -m evaluation.compile_frozen_codec_subset --input "$OUT/methods.jsonl" --search "$OUT/candidate-selected.jsonl" --output "$OUT/standalone.jsonl"
echo 'Fresh confirmation uses held-out public projects; parser/standalone compile coverage and lexical overlap limitations apply.'
