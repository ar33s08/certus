#!/usr/bin/env bash
# Lane lifecycle for the Certus bake-off. Everything we start is named
# certus_lane_<name>; the production TensorFold (:8899) is untouchable.
set -euo pipefail
IMG_VLLM=vllm/vllm-openai:nightly-aarch64
IMG_SGL=lmsysorg/sglang:qwen38-27b
MODELS=$HOME/models
CERTUS=$HOME/certus
MODEL_PATH=${MODEL_PATH:-/models/qwen3-4b-instruct}

wait_health() { # port timeout_s [container_name]
  local name=${3:-}
  for _ in $(seq 1 "$2"); do
    if curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1 || \
       curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null 2>&1; then
      echo "healthy on :$1"; return 0
    fi
    if [ -n "$name" ]; then
      local running
      running=$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null || echo gone)
      if [ "$running" != "true" ]; then
        echo "container $name died (exit $(docker inspect -f '{{.State.ExitCode}}' "$name" 2>/dev/null))"
        return 1
      fi
    fi
    sleep 2
  done
  echo "TIMEOUT waiting for :$1"; return 1
}

gpu_calm() { # wait for a contention window on the shared GB10
  local end=$((SECONDS + ${2:-600}))
  while [ $SECONDS -lt $end ]; do
    local util av
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if [ "${util:-100}" -lt 15 ] && [ "${av:-0}" -ge "${3:-5}" ]; then
      return 0
    fi
    sleep 15
  done
  return 1
}

launch() { # attempts timeout port name -- docker_args...
  local attempts=$1 tmo=$2 port=$3 name=$4; shift 4; [ "$1" = "--" ] && shift
  local i
  for i in $(seq 1 "$attempts"); do
    docker rm -f "$name" >/dev/null 2>&1
    gpu_calm || echo "WARN: launching under contention (attempt $i)"
    docker run -d --name "$name" "$@" >/dev/null
    if wait_health "$port" "$tmo" "$name"; then return 0; fi
    docker logs "$name" > "$HOME/certus/logs/lane_${name#certus_lane_}.lastfail.log" 2>&1 || true
    docker rm -f "$name" >/dev/null 2>&1
    echo "launch attempt $i failed for $name"
    sleep 30
  done
  return 1
}

case "${1:-}" in
  certus)
    launch 6 150 18400 certus_lane_certus -- \
      --gpus all --network host --restart no --shm-size=4g \
      -v "$MODELS":/models:ro -v "$CERTUS":/certus:ro \
      -e PYTHONPATH=/certus --entrypoint python3 \
      "$IMG_VLLM" \
      -m certus serve --model-dir "$MODEL_PATH" \
        --max-seqs 8 --max-len 3072 --port 18400 ${CERTUS_DTYPE:+--dtype $CERTUS_DTYPE}
    ;;
  vllm)
    mkdir -p "$HOME/certus/vllm-cache"
    launch 8 200 18401 certus_lane_vllm -- \
      --gpus all --network host --restart no --shm-size=4g -v "$MODELS":/models:ro \
      -v "$HOME/certus/vllm-cache:/root/.cache/vllm" \
      "$IMG_VLLM" \
      --model "$MODEL_PATH" --served-model-name qwen3-4b --port 18401 \
      --max-model-len 3072 --gpu-memory-utilization 0.12 --max-num-seqs 8 \
      ${VLLM_EAGER:+--enforce-eager} ${VLLM_QUANT:+--quantization $VLLM_QUANT}
    ;;
  sglang)
    mkdir -p "$HOME/certus/sgl-cache"
    launch 8 200 18402 certus_lane_sglang -- \
      --gpus all --network host --restart no --shm-size=4g -v "$MODELS":/models:ro \
      -v "$HOME/certus/sgl-cache:/root/.cache" \
      --entrypoint python3 "$IMG_SGL" \
      -m sglang.launch_server --model-path "$MODEL_PATH" --host 0.0.0.0 \
      --port 18402 --mem-fraction-static 0.12 --max-running-requests 8 \
      --context-length 3072 --disable-radix-cache ${SGLANG_QUANT:+--quantization $SGLANG_QUANT}
    ;;
  down)
    docker stop "certus_lane_${2:-}" 2>/dev/null || true
    ;;
  downall)
    for c in $(docker ps -q --filter name=certus_lane_); do docker stop "$c"; done
    ;;
  *)
    echo "usage: lane_up.sh {certus|vllm|sglang|down <name>|downall}"; exit 1
    ;;
esac
