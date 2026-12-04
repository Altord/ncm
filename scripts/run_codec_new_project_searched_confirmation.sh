#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
SRC="$BASE/codec-new-project-confirmation-2026-12-04"
OUT="$BASE/codec-new-project-searched-confirmation"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
INPUT="$SRC/methods.jsonl"
mkdir -p "$OUT"
for name in stochastic offsets combined gradient latent64 latent128 accelerated global level group; do for ext in jsonl report.json; do
  [ ! -e "$OUT/$name.$ext" ] || { echo "Existing output: $OUT/$name.$ext" >&2; exit 1; }
done; done
for name in verification.json level.ntp level-encoded.jsonl level-encoded.report.json archive.ntp encoded.jsonl encoded.report.json gpu.jsonl gpu.report.json cpu.jsonl cpu.report.json summary.json; do
  [ ! -e "$OUT/$name" ] || { echo "Existing output: $OUT/$name" >&2; exit 1; }
done
for path in "$INPUT" "$SRC/baseline.jsonl" "$SRC/baseline.report.json" "$SRC/summary.json" "$MODEL/config.yaml" "$CODEC"; do
  [ -f "$path" ] || { echo "Missing input: $path" >&2; exit 1; }
done
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_latent_adapter)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -m evaluation.test_codec_padding_template_archive
SECONDS=0
stage=stochastic
timeout 3600 .venv/bin/python -m evaluation.codec_stochastic_index_search --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$INPUT" --baseline "$SRC/baseline.jsonl" --output "$OUT/stochastic.jsonl" --batch-size 4 --samples 16 --temperature .05 --top-k 2 --seed 42 --device cuda
stage=offsets
timeout 3600 .venv/bin/python -m evaluation.codec_prefix_offset_search --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$INPUT" --baseline "$SRC/baseline.jsonl" --output "$OUT/offsets.jsonl" --offsets 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --device cuda
stage=combine
timeout 1800 .venv/bin/python -m evaluation.combine_codec_encoder_search --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$INPUT" --first "$OUT/stochastic.jsonl" --second "$OUT/offsets.jsonl" --output "$OUT/combined.jsonl" --device cuda
stage=gradient
timeout 3600 .venv/bin/python -m evaluation.codec_index_search --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$INPUT" --baseline "$SRC/baseline.jsonl" --initial-search "$OUT/combined.jsonl" --output "$OUT/gradient.jsonl" \
  --max-examples 100000 --budget 32 --rounds 4 --all-levels --device cuda
for spec in latent64:gradient:64:.01 latent128:latent64:128:.03 accelerated:latent128:384:.2; do
  IFS=: read -r name prior steps lr <<< "$spec"; stage=$name
  timeout 3600 .venv/bin/python -m evaluation.codec_latent_search --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
    --input "$INPUT" --baseline "$SRC/baseline.jsonl" --initial-search "$OUT/$prior.jsonl" --output "$OUT/$name.jsonl" \
    --steps "$steps" --lr "$lr" --device cuda
  echo "Stage $name completed at ${SECONDS}s"
done
stage=independent-stream-verification
timeout 1800 .venv/bin/python -m evaluation.verify_codec_latent_streams --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$INPUT" --search "$OUT/accelerated.jsonl" --output "$OUT/verification.json" --device cuda
stage=global-cuts
timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_screen --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$INPUT" --search "$OUT/accelerated.jsonl" --output "$OUT/global.jsonl"
stage=level-cuts
timeout 3600 .venv/bin/python -m evaluation.codec_levelwise_padding_batched --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$INPUT" --search "$OUT/accelerated.jsonl" --choices "$OUT/global.jsonl" --output "$OUT/level.jsonl" --batch-size 8
stage=level-archive
timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode encode --levelwise --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$INPUT" --search "$OUT/accelerated.jsonl" --choices "$OUT/level.jsonl" --archive "$OUT/level.ntp" --output "$OUT/level-encoded.jsonl"
stage=group-cuts
timeout 3600 .venv/bin/python -m evaluation.codec_group_template_screen --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$INPUT" --search "$OUT/accelerated.jsonl" --choices "$OUT/level.jsonl" --archive "$OUT/level.ntp" --output "$OUT/group.jsonl" --block 32 --batch-size 8
stage=group-archive
timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode encode --grouped --config "$MODEL/config.yaml" --checkpoint "$CODEC" \
  --input "$INPUT" --search "$OUT/accelerated.jsonl" --choices "$OUT/group.jsonl" --archive "$OUT/archive.ntp" --output "$OUT/encoded.jsonl"
for device in cuda cpu; do
  stage="$device decode"; name=gpu; [ "$device" != cpu ] || name=cpu
  timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode decode --device "$device" \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --archive "$OUT/archive.ntp" --output "$OUT/$name.jsonl"
done
stage=summary
.venv/bin/python - "$OUT" "$SRC" "$SECONDS" <<'PY'
import json,sys
from collections import defaultdict
from pathlib import Path
out,src=map(Path,sys.argv[1:3]); elapsed=int(sys.argv[3])
def rows(path): return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
source=rows(src/'methods.jsonl'); direct=rows(src/'direct.jsonl'); searched=rows(out/'accelerated.jsonl'); gpu=rows(out/'gpu.jsonl'); cpu=rows(out/'cpu.jsonl')
if not (len(source)==len(direct)==len(searched)==len(gpu)==len(cpu)): raise SystemExit('Record counts differ')
groups=defaultdict(lambda:{'examples':0,'direct_exact':0,'searched_exact':0}); gained=lost=0
for i,(s,d,r,g,c) in enumerate(zip(source,direct,searched,gpu,cpu)):
    if s['id']!=d['id'] or s['id']!=r['id'] or g['index']!=i or c['index']!=i or g['text']!=r['selected'] or c['text']!=g['text']:
        raise SystemExit('Saved or decoded outputs differ')
    old=d['selected']==s['target']; new=r['selected']==s['target']; key=s['source'].split('/')[0]
    groups[key]['examples']+=1; groups[key]['direct_exact']+=old; groups[key]['searched_exact']+=new
    gained+=not old and new; lost+=old and not new
search=json.loads((out/'accelerated.report.json').read_text()); group=json.loads((out/'group.report.json').read_text())
direct_summary=json.loads((src/'summary.json').read_text()); archive=(out/'archive.ntp').stat().st_size
if archive!=group['candidate_archive_bytes']: raise SystemExit('Archive size differs from estimate')
result={'examples':len(source),'direct_exact':sum(r['selected']==s['target'] for s,r in zip(source,direct)),
        'searched_exact':sum(r['selected']==s['target'] for s,r in zip(source,searched)),
        'gained_exact':gained,'lost_exact':lost,'searched_token_errors':search['selected_token_errors'],
        'projects':dict(groups),'source_utf8_bytes':direct_summary['source_utf8_bytes'],
        'direct_group_archive_bytes':direct_summary['group_archive_bytes'],'searched_group_archive_bytes':archive,
        'pooled_zlib_bytes':direct_summary['pooled_zlib_bytes'],'pooled_lzma_bytes':direct_summary['pooled_lzma_bytes'],
        'gpu_outputs_verified':len(gpu),'cpu_outputs_verified':len(cpu),'batch_wall_seconds':elapsed,
        'scope':'Known-input frozen 64-level codec with prior fixed accelerated search and grouped VQ archive. Batch wall time includes model loads, search stages, verification and archive work but excludes dataset construction and existing direct baseline.',
        'limitations':'These projects were scored previously; fixed search settings came from earlier data. Lexical screening cannot prove semantic or pretraining independence. Pooled baselines are lossless; codec outputs can be lossy. Shared model/tokenizer excluded; no generation, project compilation or behavioral test.'}
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
PY
