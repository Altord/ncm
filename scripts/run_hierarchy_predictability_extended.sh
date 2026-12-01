#!/usr/bin/env bash
# Fresh matched small probes at three seeds; no target-free generation claims.
set -euo pipefail
stage=preflight
trap 'status=$?; if [ "$status" -ne 0 ]; then echo "Stopped at $stage (exit $status); outputs preserved." >&2; fi; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
BASE=runs/context256-codec-comparison
OUT="$BASE/hierarchy-predictability-extended"
CONFIG="$BASE/codec-diverse-data-5k/config.yaml"
DATA=data/mycode/godot-csharp-method-pairs-ctx256-prompt64
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
for f in "$CONFIG" "$DATA/train.jsonl" "$DATA/validation.jsonl"; do [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }; done
if pgrep -f '[p]ython([0-9.]*)? .*(training[.](train_tokenizer|train_generator|train_searched_code_encoder)|evaluation[.]train_hierarchy_predictability_probe)' >/dev/null; then echo 'Another trainer is running.' >&2; exit 1; fi
.venv/bin/python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4*1024**3, "GPU unavailable or less than 4 GiB free"'
.venv/bin/python -m evaluation.test_hierarchy_probe_mask
for seed in 42 1337 2026; do
  for mode in causal hierarchy; do
    name="seed${seed}-${mode}"; stage=$name; marker="$OUT/$name.done"
    if [ -f "$marker" ]; then sha256sum -c "$marker" >/dev/null || { echo "Digest mismatch: $name" >&2; exit 1; }; echo "Reusing $name"; continue; fi
    for f in "$OUT/$name.json" "$OUT/$name.pt" "$OUT/$name.log"; do [ ! -e "$f" ] || { echo "Existing output: $f" >&2; exit 1; }; done
    echo "Starting $name"
    if timeout 3600 .venv/bin/python -m evaluation.train_hierarchy_predictability_probe --config "$CONFIG" --train "$DATA/train.jsonl" \
      --validation "$DATA/validation.jsonl" --output "$OUT/$name.json" --mode "$mode" --steps 3000 --eval-every 1000 --batch-size 4 --seed "$seed" --device cuda >"$OUT/$name.log" 2>&1; then :; else
      code=$?; tail -n 20 "$OUT/$name.log" >&2; exit "$code"
    fi
    sha256sum "$OUT/$name.json" "$OUT/$name.pt" >"$marker.tmp"; mv "$marker.tmp" "$marker"
    echo "Finished $name"
  done
done
stage=summary
.venv/bin/python - "$OUT" <<'PY'
import json,statistics,sys
from pathlib import Path
p=Path(sys.argv[1]); out=p/'summary.json'
if out.exists(): print(f'Preserving {out}'); raise SystemExit(0)
rows={}; diffs=[]; hashes=None
for seed in (42,1337,2026):
    rows[str(seed)]={}
    for mode in ('causal','hierarchy'):
        r=json.loads((p/f'seed{seed}-{mode}.json').read_text())
        current=(r['train_sha256'],r['validation_sha256'])
        if hashes is None: hashes=current
        if hashes!=current: raise SystemExit('Training or validation input differs')
        rows[str(seed)][mode]={'validation':r['validation'],'seconds':r['seconds'],'checkpoint_sha256':r['checkpoint_sha256']}
    diffs.append(rows[str(seed)]['hierarchy']['validation']['bits_per_token']-rows[str(seed)]['causal']['validation']['bits_per_token'])
summary={'seeds':rows,'mean_hierarchy_minus_causal_bits_per_token':statistics.mean(diffs),
         'scope':'Matched three-seed small conditional teacher-forced token-ordering probes; synthetic signature and target length supplied.',
         'limitations':'Previous rank tokens are true targets; not free-running generation, not a learned NCM VQ codec, and not an independent dataset. 3000 updates and model size are limited; no compiler, semantics or actual entropy-coder measurement.'}
with out.open('x',encoding='utf-8') as f: json.dump(summary,f,indent=2); f.write('\n')
print(f'Batch complete: {out}')
PY
