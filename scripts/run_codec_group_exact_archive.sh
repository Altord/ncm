#!/usr/bin/env bash
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/codec-group-exact-archive"
MODEL="$BASE/codec-diverse-data-5k"
CODEC="$BASE/codec-deterministic-decoder-control/decoder.pt"
mkdir -p "$OUT"
for name in new40 searched60 direct70; do for suffix in ntp encoded.jsonl encoded.report.json gpu.jsonl gpu.report.json cpu.jsonl cpu.report.json; do
  [ ! -e "$OUT/$name.$suffix" ] || { echo "Existing output: $OUT/$name.$suffix" >&2; exit 1; }
done; done
[ ! -e "$OUT/summary.json" ] || { echo 'Existing summary.' >&2; exit 1; }
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|train_searched_latent_adapter)' >/dev/null; then
  echo 'Training is running; stopping to avoid contention.' >&2; exit 1
fi
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -m evaluation.test_codec_padding_template_archive
for spec in \
  "new40:$BASE/codec-new-project-confirmation-2026-12-04/methods.jsonl:$BASE/codec-new-project-searched-confirmation/accelerated.jsonl:$BASE/codec-new-project-searched-confirmation/group.jsonl:$BASE/codec-new-project-searched-confirmation/archive.ntp" \
  "searched60:$BASE/codec-accelerated-fresh-confirmation/methods.jsonl:$BASE/codec-accelerated-continuation/rate02.jsonl:$BASE/codec-group-template-archive/searched60.cuts.jsonl:$BASE/codec-group-template-archive/searched60.archive.ntp" \
  "direct70:$BASE/codec-external-methods/methods.jsonl:$BASE/codec-direct-stream-padding-pipeline/external70.direct.jsonl:$BASE/codec-group-template-archive/external70.cuts.jsonl:$BASE/codec-group-template-archive/external70.archive.ntp"; do
  IFS=: read -r name input search choices previous <<< "$spec"; stage="$name encode"
  timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode encode --grouped --exact \
    --config "$MODEL/config.yaml" --checkpoint "$CODEC" --input "$input" --search "$search" --choices "$choices" \
    --archive "$OUT/$name.ntp" --output "$OUT/$name.encoded.jsonl"
  for device in cuda cpu; do
    stage="$name $device decode"; dest=gpu; [ "$device" != cpu ] || dest=cpu
    timeout 1800 .venv/bin/python -m evaluation.codec_padding_template_archive --mode decode --device "$device" \
      --config "$MODEL/config.yaml" --checkpoint "$CODEC" --archive "$OUT/$name.ntp" --output "$OUT/$name.$dest.jsonl"
  done
  stage="$name offline check"
  .venv/bin/python - "$input" "$OUT/$name.gpu.jsonl" "$OUT/$name.cpu.jsonl" <<'PY'
import json,sys
from pathlib import Path
def rows(path): return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
source,gpu,cpu=map(rows,sys.argv[1:])
if not (len(source)==len(gpu)==len(cpu)): raise SystemExit('Record counts differ')
if any(g['index']!=i or c['index']!=i or g['text']!=s['target'] or c['text']!=s['target'] for i,(s,g,c) in enumerate(zip(source,gpu,cpu))):
    raise SystemExit('Corrected source does not match exactly')
print(f'Fresh GPU and CPU restored {len(source)}/{len(source)} original texts exactly.')
PY
done
stage=summary
.venv/bin/python - "$OUT" "$BASE" <<'PY'
import json,lzma,sys,zlib
from pathlib import Path
from evaluation.benchmark_pooled_archive_baselines import frame,unframe
out,base=map(Path,sys.argv[1:]); result={}
specs={'new40':(base/'codec-new-project-confirmation-2026-12-04/methods.jsonl',base/'codec-new-project-searched-confirmation/archive.ntp'),
       'searched60':(base/'codec-accelerated-fresh-confirmation/methods.jsonl',base/'codec-group-template-archive/searched60.archive.ntp'),
       'direct70':(base/'codec-external-methods/methods.jsonl',base/'codec-group-template-archive/external70.archive.ntp')}
for name,(source_path,previous) in specs.items():
    source=[json.loads(x) for x in source_path.read_text(encoding='utf-8').splitlines() if x.strip()]
    r=json.loads((out/f'{name}.encoded.report.json').read_text()); frame_bytes=frame(source)
    z=zlib.compress(frame_bytes,9); l=lzma.compress(frame_bytes,preset=6); expected=[x['target'] for x in source]
    if unframe(zlib.decompress(z))!=expected or unframe(lzma.decompress(l))!=expected: raise SystemExit('Lossless baseline differs')
    result[name]={'examples':len(source),'source_utf8_bytes':sum(len(x.encode('utf-8')) for x in expected),
                  'raw_vq_exact':r['source_exact'],'restored_source_exact':r['restored_source_exact'],
                  'corrected_tokens':r['corrected_tokens'],'correction_payload_bytes':r['correction_bytes'],
                  'previous_group_archive_bytes':previous.stat().st_size,'exact_archive_bytes':r['archive_bytes'],
                  'pooled_zlib_bytes':len(z),'pooled_lzma_bytes':len(l)}
summary={'results':result,'scope':'Known-input NTP4 VQ archives include original-derived token corrections and per-record source checksums. Fresh CPU and GPU decoders restore the original text exactly.',
         'limitations':'Previously inspected datasets. Corrections require the known source at encoding and cannot correct unknown generated targets. Pooled compression is lossless but does not support independent record decode. Shared model/config/tokenizer and outer record IDs excluded.'}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2))
PY
