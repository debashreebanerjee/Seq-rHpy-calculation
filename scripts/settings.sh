# =====================================================================================================
#  Machine settings (a single Linux machine, CPUs only, no GPU, no job scheduler).  Edit if needed.
#  How many CPUs / how much RAM the PIPELINE uses is set in config/run_config.yaml -> parallel:
# =====================================================================================================

ENV_KIND=auto              # auto | conda | venv   (auto: conda if it is installed, otherwise a Python venv)
CONDA_ENV=rhpy             # name of the conda env created by scripts/setup_env.sh
CONDA_SH=""                # only if `conda` is not found in scripts: path to conda.sh,
                           #   e.g. "$HOME/miniconda3/etc/profile.d/conda.sh"
VENV_DIR=".venv"           # used when ENV_KIND=venv (relative to raghav_rhpy/)
PYTHON_BIN=python3         # Python used to create the venv (needs Python >= 3.10)

MAX_RESTARTS=5             # scripts/start.sh restarts the pipeline this often after a crash (e.g. out of memory)
NICE_LEVEL=10              # run at lower CPU priority so the machine stays usable (0 = normal priority)
KEEP_AWAKE=1               # 1 = ask systemd not to suspend the machine while the run is active (if available)
