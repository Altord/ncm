#!/usr/bin/env bash
# Bounded rounds with durable logs; the terminal bell indicates exit, including failure.
set -euo pipefail
trap 'status=$?; printf "\a" || true; exit "$status"' EXIT
cd "$(dirname "$0")/.."
root="$PWD"
out="$root/runs/ncm-hermes-research"
mkdir -p "$out/rounds"
exec 9>"$out/runner.lock"
if ! flock -n 9; then echo "A research runner is already active." >&2; exit 1; fi
export NCM_RESEARCH_STATE="$out/next-state.json"
hermes="${NCM_HERMES_BIN:-$HOME/.local/bin/hermes}"
provider="${NCM_HERMES_PROVIDER:-deepseek}"
model="${NCM_HERMES_MODEL:-deepseek-flash}"
round=0
echo "NCM Hermes research started: provider=$provider model=$model"
echo "Logs and progress: $out; Ctrl-C stops this runner."
while :; do
  round=$((round + 1))
  stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$-$round"
  log="$out/rounds/$stamp.log"
  rm -f "$NCM_RESEARCH_STATE"
  echo "[$(date -Is)] Round $round: $log"
  # A timeout prevents a stuck provider or tool call from causing a paid retry loop.
  set +e
  timeout --signal=TERM --kill-after=30 1800 "$hermes" chat \
    --provider "$provider" -m "$model" --in "$root" \
    --oneshot --max-turns 25 --query-file "$root/docs/NCM_HERMES_AUTONOMOUS_MISSION.md" \
    2>&1 | tee "$log"
  result=${PIPESTATUS[0]}
  set -e
  if (( result != 0 )); then echo "Hermes stopped with status $result; no automatic retries." >&2; exit "$result"; fi
  if ! read -r action seconds < <("$root/.venv/bin/python" - "$NCM_RESEARCH_STATE" <<'PY'
import json, pathlib, sys
try:
    state = json.loads(pathlib.Path(sys.argv[1]).read_text())
    status, wait = state['status'], state['wait_seconds']
    assert status in ('continue', 'wait', 'blocked', 'complete')
    assert type(wait) is int and 30 <= wait <= 3600
    assert isinstance(state['message'], str) and state['message'].strip()
    print(status, wait)
except (OSError, ValueError, KeyError, AssertionError, TypeError):
    print('invalid 0')
PY
  ); then echo "Could not read research state." >&2; exit 1; fi
  "$root/.venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["message"])' "$NCM_RESEARCH_STATE" 2>/dev/null || true
  case "$action" in
    continue|wait) echo "Next round in $seconds seconds."; sleep "$seconds" ;;
    complete) echo "Research objective reported complete; inspect the evidence."; exit 0 ;;
    blocked) echo "Research stopped: see the message and progress log."; exit 0 ;;
    *) echo "Missing or invalid state; stopping to prevent a retry loop." >&2; exit 1 ;;
  esac
done
