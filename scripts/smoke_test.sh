#!/bin/bash
# =====================================================================================================
#  End-to-end SMOKE TEST on synthetic proteins (no internet, tiny random-weight ESM-2, ~20-40 min).
#  Uses exactly your setup (S4 FASTA + MENV .docx with Table S2 + RSA + MENV results for every S4 chain) and
#  the same parallel CPU workers, so it proves the environment, every stage, resuming, the clean-up and all
#  experiments work on THIS machine.  Works in smoke_inputs/, smoke_project/, smoke_RESULTS/ (deleted first);
#  your inputs/ and project/ are never touched.          bash scripts/smoke_test.sh
# =====================================================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh
export RHPY_CONFIG="$RHPY_HOME/config/smoke_config.yaml"
export RHPY_LOCAL_TEST=1
rhpy_activate
rm -rf smoke_project smoke_RESULTS smoke_inputs
python tests/smoke/make_synthetic_project.py smoke_project smoke_inputs
python -m rhpy_hpc.driver run
python -m rhpy_hpc.driver status
echo
echo "SMOKE TEST PASSED -- see smoke_RESULTS/00_SUMMARY.md (numbers are meaningless: synthetic data)"
