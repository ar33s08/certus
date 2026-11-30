#!/usr/bin/env bash
# Certus bench guard: kill OUR lane containers if MemAvailable drops below
# the floor. Never touches anything not named certus_lane_*.
set -u
FLOOR_KB=${FLOOR_KB:-2621440}   # 2.5 GB
LOG=$HOME/certus/logs/guard.log
mkdir -p "$HOME/certus/logs"
echo "$(date -Is) guard started floor_kb=$FLOOR_KB" >> "$LOG"
while true; do
  avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  if [ "$avail" -lt "$FLOOR_KB" ]; then
    echo "$(date -Is) LOW MEMORY avail_kb=$avail -> killing certus lanes" >> "$LOG"
    for c in $(docker ps -q --filter name=certus_lane_); do
      docker kill "$c" >> "$LOG" 2>&1
    done
  fi
  sleep 3
done
