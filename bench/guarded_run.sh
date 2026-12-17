#!/usr/bin/env bash
# Run a benchmark command on a SHARED machine without starving other services.
#
#   * a transient systemd user scope with MemoryHigh/MemoryMax: page cache that
#     the run faults in is charged to the scope and reclaimed inside it, so the
#     run cannot push everyone else's cache out of RAM (needs the memory
#     controller delegated to the user, which is the default on systemd hosts);
#   * a CPU quota and nice;
#   * a hard timeout;
#   * a watchdog that stops the scope when MemAvailable drops below a floor or
#     when a watched process (another service) disappears or changes state.
#
# The engine sizes its expert cache from the HOST's RAM, so pass a matching
# AGA_RAM_FRACT (fraction of host RAM) below MemoryHigh, e.g. 0.45 of 251 GB
# (~113 GB) with MEM_HIGH=140G.
#
# Usage:
#   MEM_HIGH=140G MEM_MAX=160G CPU_QUOTA=1600% TIMEOUT=3600 MIN_AVAIL_GB=8 \
#   WATCH_PID=1234 bench/guarded_run.sh <command> [args...]
# Exit code: the command's, or 124 on timeout, or 137 when the watchdog fired.
set -uo pipefail
MEM_HIGH=${MEM_HIGH:-140G}
MEM_MAX=${MEM_MAX:-160G}
CPU_QUOTA=${CPU_QUOTA:-1600%}
TIMEOUT=${TIMEOUT:-3600}
MIN_AVAIL_GB=${MIN_AVAIL_GB:-8}
WATCH_PID=${WATCH_PID:-}
LOG=${GUARD_LOG:-/dev/stderr}
UNIT="aga-bench-$(date +%Y%m%d-%H%M%S)-$$"

state_of() { awk '/^State:/{print $2}' "/proc/$1/status" 2>/dev/null; }
avail_gb() { awk '/^MemAvailable:/{printf "%d", $2/1048576}' /proc/meminfo; }

watch_state0=""
[ -n "$WATCH_PID" ] && watch_state0=$(state_of "$WATCH_PID")
echo "[guard] $(date +%T) unit=$UNIT mem_high=$MEM_HIGH mem_max=$MEM_MAX cpu=$CPU_QUOTA" \
     "timeout=${TIMEOUT}s min_avail=${MIN_AVAIL_GB}GB watch=${WATCH_PID:-none}(${watch_state0:-})" \
     "avail_now=$(avail_gb)GB" >> "$LOG"

systemd-run --user --scope --quiet --unit="$UNIT" \
  -p MemoryHigh="$MEM_HIGH" -p MemoryMax="$MEM_MAX" -p CPUQuota="$CPU_QUOTA" \
  -- timeout "$TIMEOUT" nice -n 10 "$@" &
RUN=$!

fired=0
while kill -0 "$RUN" 2>/dev/null; do
  sleep 5
  a=$(avail_gb)
  reason=""
  if [ "$a" -lt "$MIN_AVAIL_GB" ]; then reason="MemAvailable ${a}GB < ${MIN_AVAIL_GB}GB"; fi
  if [ -n "$WATCH_PID" ]; then
    s=$(state_of "$WATCH_PID")
    if [ -z "$s" ]; then reason="watched pid $WATCH_PID is gone"; fi
    # Only a transition into an abnormal state counts (sleeping/running are normal).
    case "$s" in Z|T|t|X) reason="watched pid $WATCH_PID entered state $s";; esac
  fi
  if [ -n "$reason" ]; then
    echo "[guard] $(date +%T) STOP: $reason" >> "$LOG"
    systemctl --user stop "$UNIT.scope" 2>/dev/null || kill -TERM "$RUN"
    fired=1
    break
  fi
done
wait "$RUN"; rc=$?
[ "$fired" = 1 ] && rc=137
echo "[guard] $(date +%T) done rc=$rc avail_now=$(avail_gb)GB" >> "$LOG"
exit $rc
