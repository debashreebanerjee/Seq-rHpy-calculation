#!/bin/bash
# =====================================================================================================
#  ONE-TIME set-up of the Python environment (needs internet; 10-20 min):   bash scripts/setup_env.sh
#  conda (if installed) or a Python venv; CPU-only PyTorch + fair-esm; MMseqs2; then runs the unit tests.
# =====================================================================================================
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/_common.sh
KIND=$(_env_kind)
echo "environment type: $KIND"
TORCH_CPU="https://download.pytorch.org/whl/cpu"

if [ "$KIND" = "conda" ]; then
    if [ -n "${CONDA_SH:-}" ] && [ -f "$CONDA_SH" ]; then source "$CONDA_SH"; fi
    eval "$(conda shell.bash hook)"
    SOLVER=conda; command -v mamba >/dev/null 2>&1 && SOLVER=mamba
    if conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
        $SOLVER env update -n "$CONDA_ENV" -f env/environment.yml
    else
        $SOLVER env create -n "$CONDA_ENV" -f env/environment.yml
    fi
    conda activate "$CONDA_ENV"
else
    "$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 10), "need Python >= 3.10"' \
        || { echo "ERROR: $PYTHON_BIN is older than 3.10 (set PYTHON_BIN in scripts/settings.sh)"; exit 1; }
    [ -d "$VENV_DIR" ] || "$PYTHON_BIN" -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    pip install --upgrade pip
    pip install -r env/requirements.txt
fi

echo "installing CPU-only PyTorch + fair-esm"
pip install --upgrade torch --index-url "$TORCH_CPU"
pip install --upgrade fair-esm

python - <<'PY'
import importlib, os
for m in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost", "Bio", "pyarrow", "yaml", "ijson", "torch", "esm"):
    mod = importlib.import_module(m)
    print(f"  {m:10s} {getattr(mod, '__version__', 'ok')}")
import torch
print(f"  torch threads available: {torch.get_num_threads()} | CPUs: {os.cpu_count()}")
PY
export PYTHONPATH="$PWD/src"
if command -v mmseqs >/dev/null 2>&1; then
    echo "  mmseqs: $(mmseqs version)"
else
    echo "  MMseqs2 not on PATH -> downloading the static Linux binary into project/checkpoints/bin"
    python - <<'PY'
from pathlib import Path
from rhpy_seq import datasets
from rhpy_hpc import settings
root = Path(settings.load()["project_root"])
exe = datasets.ensure_mmseqs(cache_dir=root / "checkpoints" / "bin", log=print)
print("  mmseqs:", exe)
PY
fi
python -m pytest -q tests || { echo "unit tests FAILED"; exit 1; }
echo
echo "environment ready.  Next:"
echo "  1. copy your 4 input files into  $(pwd)/inputs/"
echo "  2. bash scripts/smoke_test.sh        (optional, ~20-40 min synthetic end-to-end test)"
echo "  3. bash scripts/start.sh             (the real run, in the background)"
