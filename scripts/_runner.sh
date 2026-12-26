#!/bin/bash
# internal: the background loop started by scripts/start.sh -- runs the pipeline, restarts it after a crash
cd "$(dirname "$0")/.."
source scripts/_common.sh
rhpy_activate || exit 2
LOG="$1"; shift
STATE="$RHPY_PROJECT/state"; mkdir -p "$STATE"
echo $$ > "$STATE/runner.pid"
INHIBIT=()
if [ "${KEEP_AWAKE:-1}" = "1" ] && command -v systemd-inhibit >/dev/null 2>&1 \
   && systemd-inhibit --what=sleep:idle --who=rhpy --why=test true >/dev/null 2>&1; then
    INHIBIT=(systemd-inhibit --what=sleep:idle --who=rhpy --why="rHpy pipeline running")
fi
attempt=0
while true; do
    attempt=$((attempt + 1))
    echo "==== $(date) | pipeline start (attempt $attempt) on $(hostname), $(nproc) CPUs ====" >> "$LOG"
    "${INHIBIT[@]}" nice -n "${NICE_LEVEL:-0}" python -m rhpy_hpc.driver run "$@" >> "$LOG" 2>&1
    RC=$?
    set --                                   # --redo-from etc. only for the first attempt
    echo "==== $(date) | driver exit code $RC ====" >> "$LOG"
    case $RC in
        0) echo "PIPELINE COMPLETE" >> "$LOG"; break ;;
        2) echo "A STAGE FAILED -> see $STATE/FAILED; fix it, then: bash scripts/start.sh" >> "$LOG"; break ;;
        3) echo "stopped early -> continuing" >> "$LOG" ;;
        *) if [ -f "$STATE/STOP_REQUESTED" ]; then echo "stopped by scripts/stop.sh" >> "$LOG"; break; fi
           if [ "$attempt" -gt "${MAX_RESTARTS:-5}" ]; then
               echo "crashed $attempt times (out of memory?) -> giving up; see the log, then bash scripts/start.sh" >> "$LOG"
               break
           fi
           echo "crash / kill (exit $RC, out of memory?) -> restarting in 60 s (finished work is kept)" >> "$LOG"
           sleep 60 ;;
    esac
done
rm -f "$STATE/runner.pid" "$STATE/STOP_REQUESTED"
