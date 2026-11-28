#!/usr/bin/env bash
set -euo pipefail
trap 'ncm_exit_status=$?; printf "\a" || true; exit "$ncm_exit_status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
MODEL="$BASE/codec-diverse-data-5k"
CONTROL="$BASE/codec-deterministic-decoder-control"
OUT="$BASE/codec-frozen-confirmation"
INPUT="$OUT/methods.jsonl"
for f in "$MODEL/config.yaml" "$CONTROL/decoder.pt" "$INPUT" "$OUT/methods.manifest.json"; do
 [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
for name in baseline stochastic offsets combined gradient latent64 latent128 latent512 verification summary; do
 for f in "$OUT/$name.jsonl" "$OUT/$name.report.json" "$OUT/$name.json"; do
  [ ! -e "$f" ] || { echo "Existing output: $f; stopping to preserve it." >&2; exit 1; }
 done
done
[ ! -e "$OUT/frozen-plan.json" ] || { echo "Existing frozen plan: $OUT/frozen-plan.json; stopping to preserve it." >&2; exit 1; }
if pgrep -f '[p]ython([0-9.]*)? .*training[.](train_tokenizer|train_generator|finetune_stochastic_codec_decoder)' >/dev/null; then
 echo 'A trainer is already running.' >&2; exit 1
fi
.venv/bin/python evaluation/test_codec_index_search.py
.venv/bin/python - "$MODEL/config.yaml" "$CONTROL/decoder.pt" "$INPUT" "$OUT/methods.manifest.json" "$OUT/frozen-plan.json" <<'PY'
import json,sys
from pathlib import Path
from training.data import sha256_file
cfg,ckpt,source,manifest,out=sys.argv[1:]
if sha256_file(ckpt)!='8dea692d4858554272473a3bbbb6d46df027170f416b5b632424cd5b32f95f6a': raise SystemExit('Codec checkpoint differs from 48/48 experiment')
if json.loads(Path(manifest).read_text())['dataset_sha256']!=sha256_file(source): raise SystemExit('Dataset digest differs')
plan={'input_sha256':sha256_file(source),'config_sha256':sha256_file(cfg),'checkpoint_sha256':sha256_file(ckpt),
 'settings':{'stochastic_samples':16,'temperature':.05,'top_k':2,'seed':42,'batch_size':4,'offsets':list(range(17)),
 'all_levels':True,'gradient_budget':32,'gradient_rounds':4,'latent_steps':[64,128,512],'latent_lr':[.01,.03,.05]},
 'scope':'Precommitted known-input codec evaluation, no adaptive setting choice from this dataset.'}
with Path(out).open('x',encoding='utf-8') as f: json.dump(plan,f,indent=2); f.write('\n')
print(json.dumps(plan,indent=2),flush=True)
PY
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
SECONDS=0
.venv/bin/python evaluation/godot_csharp_codec_eval.py --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$INPUT" --text-key target --code-only --batch-size 8 --output "$OUT/baseline.jsonl"
echo "Stage baseline completed at ${SECONDS}s"
.venv/bin/python -m evaluation.codec_stochastic_index_search --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$INPUT" --baseline "$OUT/baseline.jsonl" --output "$OUT/stochastic.jsonl" --batch-size 4 --samples 16 --temperature .05 --top-k 2 --seed 42 --device cuda
echo "Stage stochastic completed at ${SECONDS}s"
.venv/bin/python -m evaluation.codec_prefix_offset_search --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$INPUT" --baseline "$OUT/baseline.jsonl" --output "$OUT/offsets.jsonl" --offsets 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --device cuda
echo "Stage offsets completed at ${SECONDS}s"
.venv/bin/python -m evaluation.combine_codec_encoder_search --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$INPUT" --first "$OUT/stochastic.jsonl" --second "$OUT/offsets.jsonl" --output "$OUT/combined.jsonl" --device cuda
echo "Stage combine completed at ${SECONDS}s"
.venv/bin/python -m evaluation.codec_index_search --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$INPUT" --baseline "$OUT/baseline.jsonl" --initial-search "$OUT/combined.jsonl" --output "$OUT/gradient.jsonl" \
 --max-examples 100000 --budget 32 --rounds 4 --all-levels --device cuda
echo "Stage gradient completed at ${SECONDS}s"
for spec in latent64:combined:64:.01 latent128:latent64:128:.03 latent512:latent128:512:.05; do
 IFS=: read -r name prior steps lr <<< "$spec"
 # The 48/48 experiment starts the first latent stage from gradient output.
 if [ "$name" = latent64 ]; then prior=gradient; fi
 .venv/bin/python -m evaluation.codec_latent_search --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
  --input "$INPUT" --baseline "$OUT/baseline.jsonl" --initial-search "$OUT/$prior.jsonl" --output "$OUT/$name.jsonl" --steps "$steps" --lr "$lr" --device cuda
 echo "Stage $name completed at ${SECONDS}s"
done
.venv/bin/python -m evaluation.verify_codec_latent_streams --config "$MODEL/config.yaml" --checkpoint "$CONTROL/decoder.pt" \
 --input "$INPUT" --search "$OUT/latent512.jsonl" --output "$OUT/verification.json" --device cuda
.venv/bin/python -m evaluation.summarize_frozen_codec_confirmation --input "$INPUT" --baseline "$OUT/baseline.jsonl" \
 --search "$OUT/latent512.jsonl" --output "$OUT/summary.json"
echo "Frozen evaluation completed at ${SECONDS}s, including baseline and verification; excludes dataset build and model sharing/packing."
