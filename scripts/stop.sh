#!/bin/bash
# STOP the background run (finished work is kept; bash scripts/start.sh resumes it later)
cd "$(dirname "$0")/.."
source scripts/_common.sh
rhpy_activate >/dev/null 2>&1 || true
STATE="${RHPY_PROJECT:-$PWD/project}/state"
if [ ! -f "$STATE/runner.pid" ]; then echo "not running"; exit 0; fi
PID=$(cat "$STATE/runner.pid")
touch "$STATE/STOP_REQUESTED"
PGID=$(ps -o pgid= -p "$PID" 2>/dev/null | tr -d ' ')
if [ -n "$PGID" ]; then
    kill -TERM -- "-$PGID" 2>/dev/null
    for i in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$PGID" 2>/dev/null || true
fi
rm -f "$STATE/runner.pid" "$STATE/RUNNING.lock"
echo "stopped.  Resume later with: bash scripts/start.sh"
