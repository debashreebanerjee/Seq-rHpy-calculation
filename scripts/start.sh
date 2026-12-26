#!/bin/bash
# =====================================================================================================
#  START (or resume) the whole pipeline in the BACKGROUND -- it keeps running after you close the terminal
#  or log out, and restarts itself after a crash.  Finished work is never recomputed.
#     bash scripts/start.sh                           # start / resume
#     bash scripts/start.sh --redo-from compare_rhpy  # recompute that stage and everything after it
#  Watch:  bash scripts/status.sh        Follow the log:  tail -f logs/run_latest.log
#  Stop:   bash scripts/stop.sh
# =====================================================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh
rhpy_activate
STATE="$RHPY_PROJECT/state"; mkdir -p "$STATE" logs
if [ -f "$STATE/runner.pid" ] && kill -0 "$(cat "$STATE/runner.pid")" 2>/dev/null; then
    echo "already running (pid $(cat "$STATE/runner.pid")).  Status: bash scripts/status.sh"; exit 0
fi
if [ -f "$STATE/FAILED" ]; then
    echo "clearing the previous FAILED marker (you fixed the cause):"; head -n 3 "$STATE/FAILED"; rm -f "$STATE/FAILED"
fi
rm -f "$STATE/STOP_REQUESTED"
LOG="$PWD/logs/run_$(date +%Y%m%d_%H%M%S).log"
ln -sfn "$(basename "$LOG")" logs/run_latest.log
setsid nohup bash scripts/_runner.sh "$LOG" "$@" > /dev/null 2>&1 < /dev/null &
sleep 2
echo "pipeline started in the background (log: $LOG)"
echo "  progress:   bash scripts/status.sh"
echo "  live log:   tail -f logs/run_latest.log"
echo "  stop:       bash scripts/stop.sh"
