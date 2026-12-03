#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/neural-archive-pooled-baselines"
mkdir -p "$OUT"
for name in methods external; do [ ! -e "$OUT/$name.json" ] || { echo "Existing output: $OUT/$name.json" >&2; exit 1; }; done
stage=methods
.venv/bin/python -m evaluation.benchmark_pooled_archive_baselines \
  --input "$BASE/codec-accelerated-fresh-confirmation/methods.jsonl" \
  --neural-report "$BASE/neural-archive-cpu-roundtrip/archive.report.json" --output "$OUT/methods.json"
stage=external
.venv/bin/python -m evaluation.benchmark_pooled_archive_baselines \
  --input "$BASE/codec-external-methods/methods.jsonl" \
  --neural-report "$BASE/neural-archive-cpu-external/archive.report.json" --output "$OUT/external.json"
