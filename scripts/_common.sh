#!/bin/bash
# shared helpers (sourced by the other scripts) -- nothing to edit here
RHPY_HOME="${RHPY_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export RHPY_HOME
# shellcheck source=/dev/null
source "$RHPY_HOME/scripts/settings.sh"

_env_kind() {
    if [ "$ENV_KIND" != "auto" ]; then echo "$ENV_KIND"; return; fi
    if [ -n "${CONDA_SH:-}" ] && [ -f "$CONDA_SH" ]; then echo conda; return; fi
    if command -v conda >/dev/null 2>&1; then echo conda; return; fi
    echo venv
}

rhpy_activate() {
    local _u=0; [[ $- == *u* ]] && _u=1; set +u          # conda's activate scripts are not 'set -u' safe
    _rhpy_activate; local rc=$?
    [ "$_u" = 1 ] && set -u
    return $rc
}

_rhpy_activate() {
    local kind; kind=$(_env_kind)
    if [ "$kind" = "conda" ]; then
        if [ -n "${CONDA_SH:-}" ] && [ -f "$CONDA_SH" ]; then
            # shellcheck source=/dev/null
            source "$CONDA_SH"
        else
            eval "$(conda shell.bash hook 2>/dev/null)" || true
        fi
        conda activate "$CONDA_ENV" || { echo "ERROR: cannot activate conda env '$CONDA_ENV' (run: bash scripts/setup_env.sh)"; return 1; }
    else
        if [ -f "$RHPY_HOME/$VENV_DIR/bin/activate" ]; then
            # shellcheck source=/dev/null
            source "$RHPY_HOME/$VENV_DIR/bin/activate"
        else
            echo "ERROR: no Python environment at $RHPY_HOME/$VENV_DIR (run: bash scripts/setup_env.sh)"; return 1
        fi
    fi
    export PYTHONPATH="$RHPY_HOME/src${PYTHONPATH:+:$PYTHONPATH}"
    local proj
    proj=$(cd "$RHPY_HOME" && python - <<'PY' 2>/dev/null
import os, sys; sys.path.insert(0, os.path.join(os.environ["RHPY_HOME"], "src"))
from rhpy_hpc import settings
print(settings.load()["project_root"])
PY
)
    proj="${proj:-$RHPY_HOME/project}"
    mkdir -p "$proj" "$RHPY_HOME/logs"
    export TORCH_HOME="${TORCH_HOME:-$proj/checkpoints/torch_hub}"
    export RHPY_LOCAL_SCRATCH="${RHPY_LOCAL_SCRATCH:-$proj/scratch}"
    mkdir -p "$RHPY_LOCAL_SCRATCH"
    export PYTHONUNBUFFERED=1
    export MPLBACKEND=Agg
    export CUDA_VISIBLE_DEVICES=""            # CPU only
    export RHPY_PROJECT="$proj"
}
