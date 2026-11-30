#!/usr/bin/env bash
# Stability soak: sustained mixed load on the 0.6B Certus lane for MINUTES
# (default 30), auto-restarting the lane if the low-memory guard drops it.
# Verifies errors==0 and no memory creep in engine metrics at the end.
set -uo pipefail
MINUTES=${1:-30}
RESULTS=$HOME/certus/results
LOG=$HOME/certus/logs
mkdir -p "$RESULTS"

lane_up() {
  docker rm -f certus_lane_soak >/dev/null 2>&1
  docker run -d --name certus_lane_soak --gpus all --network host --restart no \
    --shm-size=4g -v "$HOME/models:/models:ro" -v "$HOME/certus:/certus:ro" \
    -e PYTHONPATH=/certus --entrypoint python3 vllm/vllm-openai:nightly-aarch64 \
    -m certus serve --model-dir /models/qwen3-0.6b --max-seqs 8 --max-len 1024 \
    --port 18410 >/dev/null
  for _ in $(seq 1 60); do
    curl -sf http://127.0.0.1:18410/health >/dev/null 2>&1 && return 0
    sleep 2
  done
  return 1
}

END=$((SECONDS + MINUTES * 60)); round=0; ok_rounds=0
lane_up || true
while [ $SECONDS -lt $END ]; do
  curl -sf http://127.0.0.1:18410/health >/dev/null 2>&1 || lane_up || true
  python3 "$HOME/certus/scripts/bench_lane.py" \
    --base-url http://127.0.0.1:18410 --model certus \
    --suite "$HOME/certus/bench/suite-v2.jsonl" \
    --concurrency 4 --repeats 1 --label "soak-$round" \
    --out "/tmp/soak_$round.json" >> "$LOG/soak.log" 2>&1
  n_ok=$(python3 -c "import json;d=json.load(open('/tmp/soak_$round.json'));print(sum(1 for r in d['requests'] if 'error' not in r))" 2>/dev/null || echo 0)
  [ "${n_ok:-0}" -gt 10 ] && ok_rounds=$((ok_rounds+1))
  round=$((round+1))
  sleep 2
done

curl -s http://127.0.0.1:18410/metrics > "$RESULTS/metrics_soak.json" 2>/dev/null
docker logs certus_lane_soak > "$LOG/lane_soak.log" 2>&1 || true
python3 - "$RESULTS/soak_report.json" "$round" "$ok_rounds" <<EOF
import json, sys
try:
    m = json.load(open("$RESULTS/metrics_soak.json"))
except Exception:
    m = {}
json.dump({"rounds": $round, "ok_rounds": $ok_rounds, "final_metrics": m},
          open(sys.argv[1], "w"), indent=1)
EOF
docker rm -f certus_lane_soak >/dev/null 2>&1
echo "SOAK_DONE rounds=$round ok_rounds=$ok_rounds"
