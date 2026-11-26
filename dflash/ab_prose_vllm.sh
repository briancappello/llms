#!/usr/bin/env bash
# The vLLM arm for ab_prose.sh: the same held-out prose measurement and BetterBench quick decode
# against a vLLM server that is already up (start it yourself, e.g. vllm-sly-serve), so the two
# engines can be A/B'd in one session. Logs to results/ab-prose/ (R overrides).
#
# Usage: ab_prose_vllm.sh NAME [URL]     URL defaults to http://127.0.0.1:8100
# Env: HELDOUT (data/hw_heldout60.jsonl), MAX_TOKENS (2048), SKIP_BB (0), R (results/ab-prose)
set -uo pipefail
cd "$(dirname "$0")"; R=${R:-results/ab-prose}; mkdir -p "$R"
NAME=$1; U=${2:-http://127.0.0.1:8100}; H=${HELDOUT:-data/hw_heldout60.jsonl}
say() { echo "$(date +%T) $*" | tee -a "$R/ab.log"; }
curl -sf -m 5 "$U/health" > /dev/null || { say "$NAME: no server at $U"; exit 1; }
M=$(curl -s "$U/v1/models" | python3 -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])")
say "$NAME: vLLM $U model $M"
python3 eval_served.py "$H" "$R/$NAME.heldout.json" --model "$M" --url "$U/v1" --metrics "$U/metrics" \
  --max-tokens "${MAX_TOKENS:-2048}" > "$R/$NAME.heldout.log" 2>&1 || say "$NAME heldout failed"
grep -A4 RESULT "$R/$NAME.heldout.log" | tee -a "$R/ab.log"
[ "${SKIP_BB:-0}" = 1 ] || ~/dev/better-bench/.venv/bin/betterbench run --no-update-check --endpoint "$U/v1" --model "$M" --quick --decode \
  --max-model-len 262144 --name "hemmingway-$NAME" --note arm="$NAME" --out "$R/$NAME.bb.json" > "$R/$NAME.bb.log" 2>&1 || say "$NAME betterbench failed"
grep -E "Combined|^\| (prose|chat|reasoning|summarization) " "$R/$NAME.bb.log" | tee -a "$R/ab.log"
say "$NAME done"
