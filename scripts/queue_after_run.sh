#!/usr/bin/env bash
# Start a smoke test and then a full run, only after another capped run has exited.
#
#   scripts/queue_after_run.sh <wait_for_unit> <log_dir> <smoke_config> <full_config>
#
# 1. Wait until the systemd scope <wait_for_unit> (from launch_capped.sh) is gone.
# 2. Pre-flight: wait (up to 2 h) for MemAvailable >= URA_QUEUE_MIN_AVAILABLE_GB (default 65).
# 3. Run the smoke config via launch_capped.sh; abort unless it completes cleanly.
# 4. Launch the full config via launch_capped.sh.
# Cancel at any time: kill this script's PID (see <log_dir>/queue.log).
set -uo pipefail
cd "$(dirname "$0")/.."
WAIT_UNIT="$1"; LOG_DIR="$2"; SMOKE_CFG="$3"; FULL_CFG="$4"
MIN_GB="${URA_QUEUE_MIN_AVAILABLE_GB:-65}"
mkdir -p "$LOG_DIR"; Q="$LOG_DIR/queue.log"
say() { echo "[queue] $(date '+%F %T') $*" >> "$Q"; }
say "pid $$ waiting for $WAIT_UNIT to exit"

while systemctl --user is-active --quiet "$WAIT_UNIT.scope" 2>/dev/null; do sleep 60; done
say "$WAIT_UNIT exited"
sleep 120  # let the driver release memory

for i in $(seq 1 120); do
  avail=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
  [ "$avail" -ge "$MIN_GB" ] && break
  [ "$i" -eq 1 ] && say "MemAvailable ${avail} GB < ${MIN_GB} GB; waiting"
  sleep 60
done
avail=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
if [ "$avail" -lt "$MIN_GB" ]; then say "ABORT: MemAvailable ${avail} GB after 2 h"; exit 1; fi
say "pre-flight OK: MemAvailable ${avail} GB; GPU apps: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"

run_and_wait() {  # <log> <config>
  scripts/launch_capped.sh "$1" "$2" > /dev/null
  until grep -q "^\[launch\] .* run exited" "$1" 2>/dev/null; do sleep 30; done
}

say "smoke: $SMOKE_CFG"
run_and_wait "$LOG_DIR/smoke.log" "$SMOKE_CFG"
if grep -q "TRAINING COMPLETE" "$LOG_DIR/smoke.log" && ! grep -qE "Traceback|\[watchdog\]" "$LOG_DIR/smoke.log"; then
  say "smoke passed (peak $(grep -oE 'Peak reserved: [0-9.]+GB' "$LOG_DIR/smoke.log" | sort -t: -k2 -n | tail -1))"
else
  say "ABORT: smoke failed; see $LOG_DIR/smoke.log"; exit 1
fi

say "launching full run: $FULL_CFG"
scripts/launch_capped.sh "$LOG_DIR/train.log" "$FULL_CFG" > /dev/null
sleep 5; say "$(grep '^\[launch\] unit=' "$LOG_DIR/train.log" | tail -1)"
