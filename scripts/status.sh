#!/bin/bash
# Progress: stage table, running or not, machine load, last log lines, disk use
cd "$(dirname "$0")/.."
source scripts/_common.sh
rhpy_activate >/dev/null 2>&1 || true
python -m rhpy_hpc.driver status
STATE="${RHPY_PROJECT:-$PWD/project}/state"
echo
if [ -f "$STATE/runner.pid" ] && kill -0 "$(cat "$STATE/runner.pid")" 2>/dev/null; then
    echo "RUNNING in the background (runner pid $(cat "$STATE/runner.pid")); worker processes: $(pgrep -fc 'multiprocessing.spawn' || echo 0)"
else
    echo "not running in the background"
fi
echo "load: $(cut -d' ' -f1-3 /proc/loadavg) on $(nproc) CPUs | RAM: $(free -g | awk '/Mem:/ {print $3" GB used, "$7" GB available"}')"
echo
[ -e logs/run_latest.log ] && { echo "--- last lines of logs/run_latest.log ---"; tail -n 12 logs/run_latest.log; }
echo
du -sh "${RHPY_PROJECT:-project}" 2>/dev/null; df -h "${RHPY_PROJECT:-project}" 2>/dev/null | tail -1
