#!/bin/bash
# =====================================================================================================
#  OPTIONAL: download everything that needs the internet before starting (the run downloads it anyway):
#  ESM-2 650M weights (~2.5 GB), MMseqs2, PDB files of all S2 + S4 entries (~15,000), RCSB metadata.
#  Useful if the internet connection is unreliable.  Existing files are skipped (safe to re-run).
#     bash scripts/prefetch.sh
# =====================================================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh
rhpy_activate
python -m rhpy_hpc.driver prefetch "$@" 2>&1 | tee -a "logs/prefetch_$(date +%Y%m%d_%H%M%S).log"
