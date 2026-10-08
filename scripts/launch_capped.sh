#!/usr/bin/env bash
# Launch a training run with hard memory limits for a shared unified-memory GPU (GB10).
#
#   scripts/launch_capped.sh <log_file> <config.yaml> [extra train.py args...]
#   scripts/launch_capped.sh <log_file> -- <command...>   (any command, e.g. a wandb agent)
#
# Limits (override with env vars):
#   URA_MAX_GPU_MEMORY_GB  (default 40)  CUDA caching-allocator cap, enforced in-process (main.py).
#   URA_HOST_MEMORY_MAX    (default 20G) systemd scope MemoryMax for CPU RAM (workers etc.).
#                                        GPU memory is NOT counted by the cgroup on GB10.
#   URA_MIN_AVAILABLE_GB   (default 25)  Watchdog: kill the run if system MemAvailable drops below
#                                        this. Keep it ABOVE other jobs' thresholds so this run dies first.
#   URA_PYTHON             (default .venv/bin/python)
# The run also gets oom_score_adj=1000, so the kernel OOM killer picks it first.
set -euo pipefail
cd "$(dirname "$0")/.."

LOG="$1"; shift
CONFIG="$1"; shift
export URA_MAX_GPU_MEMORY_GB="${URA_MAX_GPU_MEMORY_GB:-40}"
HOST_MAX="${URA_HOST_MEMORY_MAX:-20G}"
MIN_AVAIL_GB="${URA_MIN_AVAILABLE_GB:-25}"
PY="${URA_PYTHON:-.venv/bin/python}"
UNIT="${URA_UNIT:-ura-train-$(date +%Y%m%d-%H%M%S)}"
if [ "$CONFIG" = "--" ]; then
  CMD=("$@")
else
  CMD=("$PY" -u train.py "$CONFIG" --single "$@")
fi
mkdir -p "$(dirname "$LOG")"

echo "[launch] unit=$UNIT gpu_cap=${URA_MAX_GPU_MEMORY_GB}GB host_max=$HOST_MAX min_avail=${MIN_AVAIL_GB}GB" | tee -a "$LOG"

systemd-run --user --scope --quiet --unit="$UNIT" \
    -p MemoryMax="$HOST_MAX" -p MemorySwapMax=0 \
    /usr/bin/bash -c 'echo 1000 > /proc/self/oom_score_adj; exec "$@"' _ \
    "${CMD[@]}" >> "$LOG" 2>&1 < /dev/null &
SCOPE_PID=$!

# Watchdog: poll system MemAvailable; stop the whole scope before the box runs dry.
(
  while kill -0 "$SCOPE_PID" 2>/dev/null; do
    avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    if [ "$avail_kb" -lt $((MIN_AVAIL_GB * 1024 * 1024)) ]; then
      echo "[watchdog] $(date +%T) MemAvailable=$((avail_kb/1024/1024))GB < ${MIN_AVAIL_GB}GB: stopping $UNIT" >> "$LOG"
      systemctl --user kill --signal=SIGKILL "$UNIT.scope" 2>/dev/null || kill -9 "$SCOPE_PID" 2>/dev/null
      break
    fi
    sleep 2
  done
  echo "[launch] $(date +%T) run exited" >> "$LOG"
) &
echo "[launch] scope pid $SCOPE_PID; watchdog pid $!; log $LOG"
