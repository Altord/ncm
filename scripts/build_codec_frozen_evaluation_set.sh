#!/usr/bin/env bash
set -euo pipefail
trap 'ncm_exit_status=$?; printf "\a" || true; exit "$ncm_exit_status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
REF="$BASE/bf16-aot-64level-encoder8-nodrop-width192-rare2-5k"
WIDE="$BASE/codec-width256-encoder8-rare2-5k"
METHODS=data/mycode/godot-csharp-method-pairs-ctx256-prompt64
ROOT=data/external-codec-confirmation-2026-11-28
OUT="$BASE/codec-frozen-confirmation"
for f in "$REF/config.yaml" "$WIDE/config.yaml" "$METHODS/train.jsonl" "$METHODS/validation.jsonl" \
 examples/godot_csharp_generator_pilot/codec_compile_stress.jsonl "$BASE/codec-external-methods/methods.jsonl" \
 "$BASE/codec-fresh-godot-holdout/methods.jsonl" "$BASE/codec-diverse-5k-fresh-holdout/methods.jsonl" "$BASE/codec-diverse-training-data/methods.jsonl"; do
 [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
for f in "$OUT/methods.jsonl" "$OUT/methods.manifest.json"; do
 [ ! -e "$f" ] || { echo "Existing output: $f; stopping to preserve it." >&2; exit 1; }
done
.venv/bin/python evaluation/test_build_fresh_codec_methods_integration.py
mkdir -p "$ROOT" "$OUT"
fetch_repo() {
 local name="$1" url="$2" commit="$3" path="$ROOT/$1"
 if [ -d "$path/.git" ]; then
  [ "$(git -C "$path" remote get-url origin)" = "$url" ] || { echo "Unexpected remote: $path" >&2; exit 1; }
  if [ "$(git -C "$path" rev-parse HEAD 2>/dev/null || true)" = "$commit" ]; then return; fi
 elif [ -e "$path" ]; then
  echo "Unexpected existing directory: $path" >&2; exit 1
 else
  mkdir -p "$path"
  git -C "$path" init -q
  git -C "$path" remote add origin "$url"
 fi
 # Fetching a named ref is supported by servers that reject direct SHA fetches.
 git -C "$path" -c protocol.version=2 fetch --depth 1 origin HEAD
 [ "$(git -C "$path" rev-parse FETCH_HEAD)" = "$commit" ] || { echo "Remote HEAD changed; refusing unpinned data: $path" >&2; exit 1; }
 git -C "$path" sparse-checkout init --no-cone
 git -C "$path" sparse-checkout set --no-cone '/*.cs' '**/*.cs' '/LICENSE*' '/README*'
 git -C "$path" checkout --detach FETCH_HEAD
 [ "$(git -C "$path" rev-parse HEAD)" = "$commit" ] || { echo "Unexpected revision: $path" >&2; exit 1; }
}
fetch_repo sample https://github.com/godotmancer/SampleGodotCSharpProject.git 84452a0bb15818e88e5f67a740bf00f05e61b6f5
fetch_repo voidquest https://github.com/alex-pyslar/VoidQuest.git 348c43347722648f31e63e2a377c60b8f7907e67
fetch_repo godotgame https://github.com/chickensoft-games/GodotGame.git 93392ee8919568812e80127aef8ebf37163f2818
fetch_repo zombies https://github.com/Valks-Games/zombies.git 48e69b85f0802e25d309fee980c42ebfbfa4956c
.venv/bin/python -m evaluation.build_fresh_codec_methods --root "$ROOT" --reference-config "$REF/config.yaml" --comparison-config "$WIDE/config.yaml" \
 --method-train "$METHODS/train.jsonl" --method-validation "$METHODS/validation.jsonl" --stress examples/godot_csharp_generator_pilot/codec_compile_stress.jsonl \
 --extra-protected "$BASE/codec-external-methods/methods.jsonl" --extra-protected "$BASE/codec-fresh-godot-holdout/methods.jsonl" \
 --extra-protected "$BASE/codec-diverse-5k-fresh-holdout/methods.jsonl" --extra-protected "$BASE/codec-diverse-training-data/methods.jsonl" \
 --max-per-repository 20 --max-per-file 3 --output "$OUT/methods.jsonl"
echo 'Fixed selection: up to 20 methods per repository, three per file; no quality-driven sampling.'
