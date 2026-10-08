#!/usr/bin/env bash
# Create a W&B sweep and start N wandb agents, each in its own memory-capped
# scope (scripts/launch_capped.sh), so several short runs share the GB10.
#
#   scripts/launch_sweep.sh <entity> <project> <n_agents> [sweep.yaml]
#
# Env (per agent): URA_MAX_GPU_MEMORY_GB (default 12), URA_HOST_MEMORY_MAX
# (default 14G), URA_MIN_AVAILABLE_GB (default 25, watchdog), URA_STAGGER_S
# (default 120: seconds between agent starts, so MoGe loading and the first
# compiled steps do not peak together), URA_SWEEP_ID (join an existing sweep
# instead of creating one).
set -euo pipefail
cd "$(dirname "$0")/.."

ENTITY="$1"; PROJECT="$2"; N="$3"; SWEEP_YAML="${4:-config/sweep_v3.yaml}"
export URA_MAX_GPU_MEMORY_GB="${URA_MAX_GPU_MEMORY_GB:-12}"
export URA_HOST_MEMORY_MAX="${URA_HOST_MEMORY_MAX:-14G}"
MIN_AVAIL_GB="${URA_MIN_AVAILABLE_GB:-25}"
STAGGER="${URA_STAGGER_S:-120}"

# Pre-flight: each agent can use its GPU cap plus ~8 GB of host RAM (workers,
# MoGe), all from the same unified pool, and the watchdog floor must survive.
avail_gb=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
need_gb=$(( N * (URA_MAX_GPU_MEMORY_GB + 8) + MIN_AVAIL_GB ))
echo "[sweep] MemAvailable ${avail_gb} GB; ${N} agents need ~${need_gb} GB incl. ${MIN_AVAIL_GB} GB floor"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader || true
if [ "$avail_gb" -lt "$need_gb" ]; then
  echo "[sweep] not enough memory for ${N} agents; lower N or URA_MAX_GPU_MEMORY_GB" >&2
  exit 1
fi

set -a; [ -f .env ] && . ./.env; set +a
if [ -n "${URA_SWEEP_ID:-}" ]; then
  SWEEP_PATH="$URA_SWEEP_ID"
else
  out=$(.venv/bin/wandb sweep --entity "$ENTITY" --project "$PROJECT" "$SWEEP_YAML" 2>&1)
  echo "$out" | tail -3
  SWEEP_PATH=$(echo "$out" | grep -oE "wandb agent [^ ]+" | tail -1 | awk '{print $3}')
fi
[ -n "$SWEEP_PATH" ] || { echo "[sweep] could not create sweep" >&2; exit 1; }
LOGDIR="tmp/sweeps/$(basename "$SWEEP_PATH")"
mkdir -p "$LOGDIR"
echo "$SWEEP_PATH" > "$LOGDIR/sweep_path.txt"
echo "[sweep] $SWEEP_PATH -> logs in $LOGDIR"

for i in $(seq 1 "$N"); do
  URA_UNIT="ura-sweep-$(basename "$SWEEP_PATH")-$i" \
    setsid nohup scripts/launch_capped.sh "$LOGDIR/agent_$i.log" -- \
    .venv/bin/wandb agent "$SWEEP_PATH" > /dev/null 2>&1 < /dev/null &
  echo "[sweep] agent $i started (log $LOGDIR/agent_$i.log)"
  if [ "$i" -lt "$N" ]; then sleep "$STAGGER"; fi
done
