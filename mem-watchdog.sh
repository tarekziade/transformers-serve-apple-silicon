#!/usr/bin/env bash
# Memory watchdog for the FIM serving experiments.
# Kills the target process (default: `transformers serve`) BEFORE the laptop
# thrashes, on either of two triggers:
#   1) a target worker's phys_footprint exceeds CAP_GB   (proactive, catches fp32 blowups)
#   2) system free memory drops below MIN_FREE_PCT       (safety net)
#
# Usage: mem-watchdog.sh [--cap-gb N] [--min-free-pct N] [--pattern STR] [--interval S]
# Logs to /tmp/mem-watchdog.log. Stop with: pkill -f mem-watchdog.sh

set -u
CAP_GB=18
MIN_FREE_PCT=8
PATTERN='transformers serve'
INTERVAL=2
LOG=/tmp/mem-watchdog.log

while [ $# -gt 0 ]; do
  case "$1" in
    --cap-gb) CAP_GB=$2; shift 2;;
    --min-free-pct) MIN_FREE_PCT=$2; shift 2;;
    --pattern) PATTERN=$2; shift 2;;
    --interval) INTERVAL=$2; shift 2;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "$(ts) $*" | tee -a "$LOG"; }

footprint_gb() { # $1 = pid -> phys_footprint in GB (0 if gone)
  footprint -p "$1" 2>/dev/null | awk '/phys_footprint:/{v=$2; if($3=="GB")v=v*1024; print v/1024; exit}'
}

free_pct() {
  memory_pressure 2>/dev/null | awk -F': ' '/free percentage/{gsub(/%/,"",$2); print $2+0; exit}'
}

kill_targets() { # $1 = reason
  local reason="$1" pids p fp
  pids=$(pgrep -f "$PATTERN")
  [ -z "$pids" ] && { log "TRIGGER ($reason) but no '$PATTERN' process to kill"; return; }
  for p in $pids; do
    fp=$(footprint_gb "$p"); fp=${fp:-?}
    log "KILL pid=$p phys_footprint=${fp}GB reason=$reason"
  done
  pkill -9 -f "$PATTERN"
}

log "watchdog START cap=${CAP_GB}GB min_free=${MIN_FREE_PCT}% pattern='$PATTERN' interval=${INTERVAL}s pid=$$"
while true; do
  # trigger 1: any target worker over the cap
  for pid in $(pgrep -f "$PATTERN"); do
    fp=$(footprint_gb "$pid")
    [ -z "$fp" ] && continue
    if awk "BEGIN{exit !($fp > $CAP_GB)}"; then
      kill_targets "footprint ${fp}GB > cap ${CAP_GB}GB (pid $pid)"
      break
    fi
  done
  # trigger 2: system free memory too low
  fp_pct=$(free_pct)
  if [ -n "$fp_pct" ] && awk "BEGIN{exit !($fp_pct < $MIN_FREE_PCT)}"; then
    kill_targets "system free ${fp_pct}% < ${MIN_FREE_PCT}%"
  fi
  sleep "$INTERVAL"
done
