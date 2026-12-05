#!/usr/bin/env bash
# validate_speedup.sh — after a fused-kernel change: lane up, bench, HF parity, receipts.
# Usage: bash validate_speedup.sh [tag]
set -uo pipefail
TAG="${1:-fused}"
SIZE="${2:-0.6b}"          # 0.6b | 4b
CERTUS=~/certus
if [ "$SIZE" = "4b" ]; then
  MODEL_DIR=/models/qwen3-4b-instruct
  PORT=18400
  NAME="certus_lane_4b"
  THRESH=14000
else
  MODEL_DIR=/models/qwen3-0.6b
  PORT=18410
  NAME="certus_lane_06"
  THRESH=12000
fi
IMG_VLLM="vllm/vllm-openai:nightly-aarch64"

avail_mb() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }

launch_lane() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" --gpus all --network host --restart no \
    --shm-size=4g -v ~/models:/models:ro -v "$CERTUS":/certus:ro \
    -e PYTHONPATH=/certus --entrypoint python3 "$IMG_VLLM" \
    -m certus serve --model-dir $MODEL_DIR \
      --max-seqs 8 --max-len 3072 --port "$PORT" >/dev/null
}

healthy() {
  docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null | grep -q true || return 1
  curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1
}

for attempt in $(seq 1 60); do
  AV=$(avail_mb)
  if [ "$AV" -gt "$THRESH" ]; then
    echo "attempt $attempt av=${AV}MB launching lane"
    launch_lane
    for i in $(seq 1 30); do healthy && break; sleep 3; done
  else
    [ $((attempt % 10)) -eq 1 ] && echo "attempt $attempt av=${AV}MB waiting"
  fi
  healthy && break
  docker logs "$NAME" > "$CERTUS/logs/lane_$TAG.lastfail.log" 2>&1 || true
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  sleep 30
done
if ! healthy; then echo "LANE_FAILED"; exit 1; fi
echo "lane healthy on :$PORT"

python3 "$CERTUS/scripts/bench_lane.py" --base-url "http://127.0.0.1:$PORT" \
  --model certus --suite "$CERTUS/bench/suite-v2.jsonl" --concurrency 1 \
  --repeats 2 --label "certus-$SIZE-$TAG-c1" \
  --out "$CERTUS/results/certus-${SIZE}_${TAG}_c1.json"
python3 "$CERTUS/scripts/bench_lane.py" --base-url "http://127.0.0.1:$PORT" \
  --model certus --suite "$CERTUS/bench/suite-v2.jsonl" --concurrency 8 \
  --repeats 1 --label "certus-$SIZE-$TAG-c8" \
  --out "$CERTUS/results/certus-${SIZE}_${TAG}_c8.json"
docker run --rm --gpus all --network host --shm-size=4g -v ~/models:/models:ro -v "$CERTUS":/certus:ro \
  --entrypoint python3 "$IMG_VLLM" \
  /certus/scripts/verify_vs_hf.py --base-url "http://127.0.0.1:$PORT" \
  --model-dir $MODEL_DIR --model-name certus \
  --suite /certus/bench/suite-v2.jsonl --limit 6
python3 "$CERTUS/scripts/receipts.py" --base-url "http://127.0.0.1:$PORT" \
  --suite "$CERTUS/bench/suite-v2.jsonl" --limit 6 \
  --out "$CERTUS/logs/receipts_$TAG.json" || true
curl -s "http://127.0.0.1:$PORT/metrics"; echo
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo VALIDATE_DONE
