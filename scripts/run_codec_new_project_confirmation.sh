#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-new-project-confirmation-2026-12-04"
ROOT=data/external-codec-confirmation-2026-12-04
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
METHODS=data/mycode/godot-csharp-method-pairs-ctx256-prompt64
REF="$BASE/bf16-aot-64level-encoder8-nodrop-width192-rare2-5k"
WIDE="$BASE/codec-width256-encoder8-rare2-5k"
mkdir -p "$OUT" "$ROOT"
for suffix in methods.jsonl methods.manifest.json baseline.jsonl baseline.report.json direct.jsonl direct.report.json global.jsonl global.report.json level.jsonl level.report.json level.ntp level-encoded.jsonl level-encoded.report.json group.jsonl group.report.json archive.ntp encoded.jsonl encoded.report.json gpu.jsonl gpu.report.json cpu.jsonl cpu.report.json summary.json; do
  [ ! -e "$OUT/$suffix" ] || { echo "Existing output: $OUT/$suffix; stopping to preserve it." >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_latent_adapter)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
fetch_repo() {
  local name="$1" url="$2" commit="$3" path="$ROOT/$1"
  if [ -d "$path/.git" ]; then
    [ "$(git -C "$path" remote get-url origin)" = "$url" ] || { echo "Unexpected remote: $path" >&2; exit 1; }
    if [ "$(git -C "$path" rev-parse HEAD 2>/dev/null || true)" = "$commit" ]; then return; fi
    echo "Existing checkout differs; preserving $path" >&2; exit 1
  elif [ -e "$path" ]; then echo "Unexpected existing path: $path" >&2; exit 1
  else mkdir -p "$path"; git -C "$path" init -q; git -C "$path" remote add origin "$url"; fi
  git -C "$path" -c protocol.version=2 fetch --depth 1 --filter=blob:none origin HEAD
  [ "$(git -C "$path" rev-parse FETCH_HEAD)" = "$commit" ] || { echo "Remote HEAD changed: $url" >&2; exit 1; }
  git -C "$path" sparse-checkout init --no-cone
  git -C "$path" sparse-checkout set --no-cone '/*.cs' '**/*.cs' '/LICENSE*' '/README*'
  git -C "$path" checkout --detach FETCH_HEAD
  [ "$(git -C "$path" rev-parse HEAD)" = "$commit" ] || { echo "Unexpected commit: $path" >&2; exit 1; }
}
stage=fetch
fetch_repo base2d https://github.com/Neroshi/game-base-2D-csharp.git f896d1d9359ab56d7dd05cc02390ababa5d0436d
fetch_repo saveload https://github.com/chrisizeful/SaveLoad.git 3d3180813cb0a43e4ece42ea7499b29dda430d9e
fetch_repo godotrts https://github.com/Valks-Games/GodotRTS.git 22839398dc9ad83b204ac4d7859dbdd6f57ecc7f
stage=dataset
timeout 1800 .venv/bin/python -m evaluation.build_fresh_codec_methods --root "$ROOT" --reference-config "$REF/config.yaml" --comparison-config "$WIDE/config.yaml" \
  --method-train "$METHODS/train.jsonl" --method-validation "$METHODS/validation.jsonl" --stress examples/godot_csharp_generator_pilot/codec_compile_stress.jsonl \
  --extra-protected "$BASE/codec-external-methods/methods.jsonl" --extra-protected "$BASE/codec-fresh-godot-holdout/methods.jsonl" \
  --extra-protected "$BASE/codec-diverse-5k-fresh-holdout/methods.jsonl" --extra-protected "$BASE/codec-diverse-training-data/methods.jsonl" \
  --extra-protected "$BASE/codec-frozen-confirmation/methods.jsonl" --extra-protected "$BASE/codec-accelerated-fresh-confirmation/methods.jsonl" \
  --max-per-repository 20 --max-per-file 3 --output "$OUT/methods.jsonl"
stage=baseline
timeout 1800 .venv/bin/python evaluation/godot_csharp_codec_eval.py --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$OUT/methods.jsonl" --text-key target --code-only --batch-size 8 --output "$OUT/baseline.jsonl"
stage=direct
timeout 1800 .venv/bin/python -m evaluation.save_direct_codec_streams --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$OUT/methods.jsonl" --baseline "$OUT/baseline.jsonl" --output "$OUT/direct.jsonl" --batch-size 8
stage=global-cuts
timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_screen --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$OUT/methods.jsonl" --search "$OUT/direct.jsonl" --output "$OUT/global.jsonl"
stage=level-cuts
timeout 3600 .venv/bin/python -m evaluation.codec_levelwise_padding_batched --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$OUT/methods.jsonl" --search "$OUT/direct.jsonl" --choices "$OUT/global.jsonl" --output "$OUT/level.jsonl" --batch-size 8
stage=level-archive
timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode encode --levelwise --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$OUT/methods.jsonl" --search "$OUT/direct.jsonl" --choices "$OUT/level.jsonl" --archive "$OUT/level.ntp" --output "$OUT/level-encoded.jsonl"
stage=group-cuts
timeout 3600 .venv/bin/python -m evaluation.codec_group_template_screen --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$OUT/methods.jsonl" --search "$OUT/direct.jsonl" --choices "$OUT/level.jsonl" --archive "$OUT/level.ntp" --output "$OUT/group.jsonl" --block 32 --batch-size 8
stage=group-archive
timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode encode --grouped --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$OUT/methods.jsonl" --search "$OUT/direct.jsonl" --choices "$OUT/group.jsonl" --archive "$OUT/archive.ntp" --output "$OUT/encoded.jsonl"
for device in cuda cpu; do
  stage="$device decode"; name=gpu; [ "$device" != cpu ] || name=cpu
  timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode decode --device "$device" \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --archive "$OUT/archive.ntp" --output "$OUT/$name.jsonl"
done
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,lzma,sys,zlib
from collections import Counter
from pathlib import Path
from evaluation.benchmark_pooled_archive_baselines import frame,unframe
out=Path(sys.argv[1])
def rows(name): return [json.loads(x) for x in (out/name).read_text(encoding='utf-8').splitlines() if x.strip()]
source,direct,gpu,cpu=(rows(x) for x in ('methods.jsonl','direct.jsonl','gpu.jsonl','cpu.jsonl'))
if not (len(source)==len(direct)==len(gpu)==len(cpu)): raise SystemExit('Record counts differ')
if any(s['id']!=r['id'] or g['index']!=i or c['index']!=i or g['text']!=r['selected'] or c['text']!=g['text']
       for i,(s,r,g,c) in enumerate(zip(source,direct,gpu,cpu))): raise SystemExit('Decoded outputs differ')
group=json.loads((out/'group.report.json').read_text()); archive=(out/'archive.ntp').stat().st_size
if archive!=group['candidate_archive_bytes']: raise SystemExit('Archive size differs from estimate')
blob=frame(source); z=zlib.compress(blob,9); l=lzma.compress(blob,preset=6)
if unframe(zlib.decompress(z))!=[s['target'] for s in source] or unframe(lzma.decompress(l))!=[s['target'] for s in source]:
    raise SystemExit('Pooled baselines do not round trip')
projects=Counter(r['source'].split('/')[0] for r in source)
exact=sum(s['target']==g['text'] for s,g in zip(source,gpu))
result={'examples':len(source),'projects':dict(projects),'direct_exact':exact,'source_utf8_bytes':sum(len(r['target'].encode('utf-8')) for r in source),
        'level_archive_bytes':(out/'level.ntp').stat().st_size,'group_archive_bytes':archive,
        'gpu_outputs_verified':len(gpu),'cpu_outputs_verified':len(cpu),'pooled_zlib_bytes':len(z),'pooled_lzma_bytes':len(l),
        'level_selection_seconds':json.loads((out/'level.report.json').read_text())['seconds'],
        'group_selection_seconds':group['seconds'],
        'scope':'Direct known-input frozen codec and fixed 64-level text-preserving group archive; target used for length and offline accuracy scoring only.',
        'limitations':'Pinned public projects with lexical overlap screening, not proof of semantic or pretraining independence. Group selection preserves decoded text, which may differ from source. Pooled baselines are lossless and do not support independent record decode. Shared models excluded; no compilation, behavioral, or generation test.'}
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
PY
