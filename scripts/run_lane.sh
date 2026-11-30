#!/usr/bin/env bash
# Serial lane runner: brings up one engine, samples GPU contention, benches
# c=1 and c=8 (with lane-death retries), tears the lane down.
# Only ever touches certus_lane_* containers. Production TensorFold untouched.
set -uo pipefail
LANE=${1:?usage: run_lane.sh <certus|vllm|sglang>}
RESULTS=$HOME/certus/results
SUITE=$HOME/certus/bench/suite-v2.jsonl
mkdir -p "$RESULTS"

LBL=${LBL_PREFIX:-$LANE}
MODEL=${MODEL_OVERRIDE:-}
case "$LANE" in
  certus) PORT=18400; MODEL=${MODEL:-certus} ;;
  vllm)   PORT=18401; MODEL=${MODEL:-qwen3-4b} ;;
  sglang) PORT=18402; MODEL=${MODEL:-${MODEL_PATH:-/models/qwen3-4b-instruct}} ;;
esac

lane_up() {
  docker rm -f "certus_lane_$LANE" >/dev/null 2>&1
  bash "$HOME/certus/scripts/lane_up.sh" "$LANE"
}

wait_mem() { # min_gb timeout_s
  local end=$((SECONDS + $2))
  while [ $SECONDS -lt $end ]; do
    local av
    av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    [ "$av" -ge "$1" ] && return 0
    sleep 10
  done
  return 1
}

gpu_calm() { # timeout_s min_avail_gb — wait for a quiet window on the shared GPU
  local end=$((SECONDS + ${1:-240}))
  while [ $SECONDS -lt $end ]; do
    local util av
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if [ "${util:-100}" -lt 15 ] && [ "${av:-0}" -ge "${2:-5}" ]; then
      sleep 3
      return 0
    fi
    sleep 10
  done
  return 1
}

( while true; do
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1
    sleep 5
  done ) > "$RESULTS/util_${LBL}.csv" 2>/dev/null &
SAMP=$!

wait_mem 3 600 || echo "WARN: starting lane with <3GB free"
lane_up || { kill $SAMP 2>/dev/null; echo "LANE_FAILED $LANE"; exit 1; }

bench() { # cond extra_args...
  local cond=$1; shift
  local attempt out errs total
  for attempt in 1 2 3; do
    gpu_calm 240 5 || echo "WARN: bench attempt under contention"
    out="$RESULTS/${LBL}_${cond}.json"
    python3 "$HOME/certus/scripts/bench_lane.py" \
      --base-url "http://127.0.0.1:$PORT" --model "$MODEL" --suite "$SUITE" \
      --label "$LBL-$cond-a$attempt" --out "$out" "$@"
    total=$(python3 -c "import json;d=json.load(open('$out'));print(len(d['requests']))")
    errs=$(python3 -c "import json;d=json.load(open('$out'));print(len(d['errors']))")
    if [ "$total" -gt 0 ] && [ $((errs * 4)) -lt "$total" ]; then
      echo "$cond OK attempt=$attempt n=$total errs=$errs"
      return 0
    fi
    echo "$cond attempt=$attempt n=$total errs=$errs -> retry"
    wait_mem 3 300 || true
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || lane_up || true
  done
  echo "$cond GAVE_UP after retries"
  return 1
}

bench c1 --concurrency 1 --repeats 2
bench c8 --concurrency 8 --repeats 1

curl -s "http://127.0.0.1:$PORT/metrics" > "$RESULTS/metrics_${LBL}.json" 2>/dev/null \
  || curl -s "http://127.0.0.1:$PORT/get_server_info" > "$RESULTS/metrics_${LBL}.json" 2>/dev/null \
  || echo '{}' > "$RESULTS/metrics_${LBL}.json"

docker logs "certus_lane_$LANE" > "$HOME/certus/logs/lane_${LANE}.log" 2>&1 || true
bash "$HOME/certus/scripts/lane_up.sh" down "$LANE"
kill $SAMP 2>/dev/null
echo "DONE $LANE"
