#!/usr/bin/env bash
# Stop a run started by scripts/launch_capped.sh so it can be resumed seamlessly.
#
#   scripts/stop_run.sh <unit>        e.g. scripts/stop_run.sh ura-train-r9
#
# SIGTERM goes to the trainer process only: it finishes the current batch,
# writes models/last.pt and exits; resume with --resume-run <run name>.
# (Signalling the whole scope also hits the W&B service and the DataLoader
# workers, and the trainer dies on their broken pipes before it can save.)
set -euo pipefail
UNIT="${1:?unit name, e.g. ura-train-r9}"
CGROUP=$(systemctl --user show -p ControlGroup --value "$UNIT.scope")
[ -n "$CGROUP" ] || { echo "no such scope: $UNIT" >&2; exit 1; }
PIDS=$(cat "/sys/fs/cgroup$CGROUP/cgroup.procs")
MAIN=""
for p in $PIDS; do
  cmd=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null || true)
  parent=$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null || echo 0)
  pcmd=$(tr '\0' ' ' < "/proc/$parent/cmdline" 2>/dev/null || true)
  # The trainer: train.py whose parent is not itself a train.py (workers are).
  if [[ "$cmd" == *train.py* && "$pcmd" != *train.py* ]]; then MAIN=$p; fi
done
[ -n "$MAIN" ] || { echo "trainer process not found in $UNIT" >&2; exit 1; }
echo "SIGTERM -> $MAIN ($UNIT); it saves models/last.pt at the end of the current batch"
kill -TERM "$MAIN"
