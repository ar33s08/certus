#!/usr/bin/env bash
# hf_verify_only.sh — retry HF-parity verify for the 0.6B lane until it fits.
set -uo pipefail
CERTUS=~/certus
PORT=18410
NAME="certus_lane_06"
IMG_VLLM="vllm/vllm-openai:nightly-aarch64"
avail_mb() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }

for attempt in $(seq 1 60); do
  AV=$(avail_mb)
  if [ "$AV" -gt 12000 ]; then
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    docker run -d --name "$NAME" --gpus all --network host --restart no \
      --shm-size=4g -v ~/models:/models:ro -v "$CERTUS":/certus:ro \
      -e PYTHONPATH=/certus --entrypoint python3 "$IMG_VLLM" \
      -m certus serve --model-dir /models/qwen3-0.6b \
        --max-seqs 8 --max-len 3072 --port "$PORT" >/dev/null
    ok=0
    for i in $(seq 1 30); do
      curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
      sleep 3
    done
    if [ "$ok" = 1 ]; then
      OUT=$(docker run --rm --gpus all --network host --shm-size=4g \
        -v ~/models:/models:ro -v "$CERTUS":/certus:ro \
        --entrypoint python3 "$IMG_VLLM" \
        /certus/scripts/verify_vs_hf.py --base-url "http://127.0.0.1:$PORT" \
        --model-dir /models/qwen3-0.6b --model-name certus \
        --suite /certus/bench/suite-v2.jsonl --limit 6 2>&1 | tail -10)
      echo "$OUT"
      if echo "$OUT" | grep -q "IDENTICAL\|DIVERGED"; then
        docker rm -f "$NAME" >/dev/null 2>&1 || true
        echo VERIFY_DONE
        exit 0
      fi
    fi
    docker rm -f "$NAME" >/dev/null 2>&1 || true
  fi
  [ $((attempt % 10)) -eq 1 ] && echo "attempt $attempt av=${AV}MB"
  sleep 30
done
echo VERIFY_FAILED
exit 1
