#!/usr/bin/env bash
# Persistent shoot-out daemon: keep trying vLLM and SGLang lanes until each
# produces a valid bench (>=70% requests OK) or the wall deadline hits.
# Certus numbers were captured earlier at the same contention conditions.
set -uo pipefail
RESULTS=$HOME/certus/results
DEADLINE=$((SECONDS + ${MAXWALL:-10800}))
mkdir -p "$RESULTS"

valid() { # file -> 0 if >=70% requests OK and >=10 OK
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

pass() { # lane -> 0 if both c1/c8 valid
  valid "$RESULTS/${1}_c1.json" && valid "$RESULTS/${1}_c8.json"
}

while [ $SECONDS -lt $DEADLINE ]; do
  remaining=""
  for lane in certus vllm-eager sglang; do
    pass "$lane" || remaining="$remaining $lane"
  done
  [ -z "$remaining" ] && { echo "ALL_VALID"; break; }
  for lane in $remaining; do
    echo "=== $(date +%H:%M) attempting $lane"
    case "$lane" in
      vllm-eager) LANE_ARG=vllm; export VLLM_EAGER=1 LBL_PREFIX=vllm-eager ;;
      *) LANE_ARG="$lane"; unset VLLM_EAGER LBL_PREFIX ;;
    esac
    bash "$HOME/certus/scripts/run_lane.sh" "$LANE_ARG" 2>&1 | tail -25
  done
done
echo "=== daemon done $(date +%H:%M) remaining:${remaining:-none}"
