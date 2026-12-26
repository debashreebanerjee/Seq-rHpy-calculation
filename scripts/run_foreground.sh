#!/bin/bash
# Run the pipeline in THIS terminal (e.g. inside tmux/screen) instead of the background; Ctrl-C stops it.
#     bash scripts/run_foreground.sh
#     bash scripts/run_foreground.sh --only exp4_groups,exp5_robustness
cd "$(dirname "$0")/.."
source scripts/_common.sh
rhpy_activate || exit 2
exec nice -n "${NICE_LEVEL:-0}" python -m rhpy_hpc.driver run "$@"
