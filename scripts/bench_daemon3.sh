#!/usr/bin/env bash
# Shoot-out daemon v3: guaranteed 0.6B three-way first (boots in seconds,
# survives bursts), then persistent 4B attempts (certus, vLLM-eager, SGLang).
set -uo pipefail
RESULTS=$HOME/certus/results
DEADLINE=$((SECONDS + ${MAXWALL:-7200}))
mkdir -p "$RESULTS"

valid() {
  python3 - "$1" <<'EOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    ok = sum(1 for r in d["requests"] if "error" not in r)
    bad = len(d["requests"]) - ok
    sys.exit(0 if ok >= 10 and bad * 10 < len(d["requests"]) * 3 else 1)
except Exception:
    sys.exit(1)
EOF
}

# triple format: lane|lbl_prefix|model_path|eager
QUEUE="vllm|vllm-06b|/models/qwen3-0.6b|1 sglang|sglang-06b|/models/qwen3-0.6b|0 certus|certus-06b|/models/qwen3-0.6b|0 certus|certus|/models/qwen3-4b-instruct|0 vllm|vllm-eager|/models/qwen3-4b-instruct|1 sglang|sglang|/models/qwen3-4b-instruct|0"

remaining=($QUEUE)
while [ $SECONDS -lt $DEADLINE ] && [ ${#remaining[@]} -gt 0 ]; do
  next=()
  for triple in "${remaining[@]}"; do
    IFS='|' read -r lane lbl mpath eager <<< "$triple"
    if valid "$RESULTS/${lbl}_c1.json" && valid "$RESULTS/${lbl}_c8.json"; then
      echo "=== $lbl ALREADY_VALID"
      continue
    fi
    echo "=== $(date +%H:%M) attempting $lbl"
    export LBL_PREFIX="$lbl" MODEL_PATH="$mpath"
    [ "$eager" = 1 ] && export VLLM_EAGER=1 || unset VLLM_EAGER
    unset MODEL_OVERRIDE
    bash "$HOME/certus/scripts/run_lane.sh" "$lane" 2>&1 | tail -20
    if valid "$RESULTS/${lbl}_c1.json" && valid "$RESULTS/${lbl}_c8.json"; then
      echo "=== $lbl VALID"
    else
      next+=("$triple")
    fi
  done
  if [ ${#next[@]} -eq 0 ]; then remaining=(); break; fi
  remaining=("${next[@]}")
done
echo "=== daemon3 done $(date +%H:%M) remaining=${#remaining[@]}"
