"""Experiment 6 -- reproducibility package (RESULTS/exp6_reproducibility/).

  environment/            pip freeze, conda export, python / torch / CPU / RAM info, parallel settings
  configs/                run_config.yaml, scripts/settings.sh, the full pipeline configuration and run signature
  model_checkpoints/      frozen contact bundle, strip-smoothing bundle, candidate fit report, selection JSONs
  datasets/               S2 split, chain audits, leakage audit, S4 chain table, evaluation chains, input inventory
  CHECKSUMS_sha256.csv    SHA-256 of every input, checkpoint, source file and result table
  source_code.zip         src/ + tests/ + hpc/ + config/ + env/ + README (the exact code that produced the results)
  REPRODUCE.md            the commands that reproduce every number
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

from rhpy_seq.io_utils import sha256_file


def _run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        return r.stdout + (r.stderr if r.returncode else "")
    except Exception as exc:          # noqa: BLE001
        return f"unavailable: {exc}"


def _link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def run(c):
    d = c.results / "exp6_reproducibility"
    d.mkdir(parents=True, exist_ok=True)
    home = Path(c.S["_home"])
    # ---- environment ---------------------------------------------------------------------------------------
    env = d / "environment"
    env.mkdir(exist_ok=True)
    (env / "pip_freeze.txt").write_text(_run([sys.executable, "-m", "pip", "freeze"]))
    conda = shutil.which("conda") or shutil.which("mamba")
    if conda:
        (env / "conda_env_export.yml").write_text(_run([conda, "env", "export", "--no-builds"]))
    info = dict(python=sys.version, platform=platform.platform(), executable=sys.executable,
                hostname=platform.node(), created=time.strftime("%Y-%m-%d %H:%M:%S"),
                scheduler={k: v for k, v in os.environ.items() if k.startswith(("SLURM_", "PBS_"))})
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    cuda_available=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as exc:          # noqa: BLE001
        info["torch"] = f"unavailable: {exc}"
    for mod in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost", "Bio", "pyarrow", "esm"):
        try:
            info[f"version_{mod}"] = getattr(__import__(mod), "__version__", "?")
        except Exception:
            info[f"version_{mod}"] = None
    from rhpy_seq import datasets
    info["mmseqs2"] = dict(datasets.MMSEQS_INFO) if datasets.MMSEQS_INFO else "see project/datasets/leakage_audit.json"
    (env / "system_info.json").write_text(json.dumps(info, indent=1, default=str))
    (env / "nvidia_smi.txt").write_text(_run(["nvidia-smi"]))
    (env / "lscpu.txt").write_text(_run(["lscpu"]))
    (env / "memory.txt").write_text(_run(["free", "-g"]))
    from .. import parallel as PAR
    (env / "parallel_settings.json").write_text(json.dumps(dict(esm=PAR.plan(c.S, "esm"), per_part=PAR.plan(c.S, "cpu"),
                                                                config=c.S.get("parallel")), indent=1, default=str))
    # ---- configs -------------------------------------------------------------------------------------------------
    cf = d / "configs"
    cf.mkdir(exist_ok=True)
    for src in (Path(c.S["_config_file"]), home / "scripts" / "settings.sh", home / "env" / "environment.yml"):
        if src.exists():
            shutil.copy2(src, cf / src.name)
    for p in sorted((c.root / "reports").glob("config_*.json")):
        shutil.copy2(p, cf / p.name)
    (cf / "run_signature.json").write_text(json.dumps(dict(run_signature=c.cfg["RUN_SIGNATURE"],
                                                           resume_state=c.cfg.get("RESUME_STATE"),
                                                           split_sha=c.cfg.get("SPLIT_SHA"),
                                                           run_mode=c.S["run_mode"], s4_scope=c.S["s4_scope"]),
                                                      indent=1))
    # ---- checkpoints + datasets -----------------------------------------------------------------------------------
    mc = d / "model_checkpoints"
    for p in sorted((c.root / "models" / "final").glob("*")):
        if p.is_file():
            _link_or_copy(p, mc / p.name)
    for p in (c.root / "models" / "candidates" / "fit_report.json",):
        if p.exists():
            _link_or_copy(p, mc / p.name)
    ds = d / "datasets"
    ds.mkdir(exist_ok=True)
    for rel in ("datasets/s2_split.csv", "datasets/s2_chain_audit.csv", "datasets/s2_removed_chains.csv",
                "datasets/leakage_audit.json", "datasets/s2_id_recovery.json", "datasets/s4_chains.csv",
                "datasets/s4_similarity_to_s2.csv", "derived/eval_chains.json", "derived/eval_chain_identity.csv",
                "reports/input_inventory.json", "s4_test_results/s4_structure_mapping_audit.csv"):
        p = c.root / rel
        if p.exists():
            shutil.copy2(p, ds / p.name)
    # ---- source -------------------------------------------------------------------------------------------------
    zp = d / "source_code.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("src", "tests", "scripts", "config", "env", "docs"):
            for p in sorted((home / sub).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith((".pyc", ".log")):
                    z.write(p, p.relative_to(home))
        for p in home.glob("README*.md"):
            z.write(p, p.relative_to(home))
    # ---- checksums ------------------------------------------------------------------------------------------------
    rows = []
    for kind, files in (("input", [p for p in (c.root / "inputs").rglob("*") if p.is_file()]),
                        ("checkpoint", [p for p in (c.root / "models" / "final").glob("*") if p.is_file()]),
                        ("source", [p for p in (home / "src").rglob("*.py")]),
                        ("result", [p for p in c.results.rglob("*") if p.is_file() and "exp6_reproducibility" not in
                                    p.parts and p.stat().st_size < 2e9])):
        for p in sorted(files):
            rows.append(dict(kind=kind, path=str(p.relative_to(home)) if str(p).startswith(str(home)) else str(p),
                             bytes=p.stat().st_size, sha256=sha256_file(p)))
    pd.DataFrame(rows).to_csv(d / "CHECKSUMS_sha256.csv", index=False)
    (d / "REPRODUCE.md").write_text(REPRODUCE.format(sig=c.cfg["RUN_SIGNATURE"], mode=c.S["run_mode"],
                                                     scope=c.S["s4_scope"]))
    c.log(f"Experiment 6: reproducibility package in {d}")
    return dict(files_checksummed=len(rows), source_zip_mb=round(zp.stat().st_size / 1e6, 2))


REPRODUCE = """# Reproducing every result

Run signature of this run: `{sig}` (mode `{mode}`, S4 scope `{scope}`).

1. Environment: `conda env create -f env/environment.yml` (exact versions used: `environment/pip_freeze.txt`,
   `environment/conda_env_export.yml`; hardware: `environment/system_info.json`).
2. Code: unzip `source_code.zip` into a folder (this is `raghav_rhpy/`).
3. Inputs: copy the files listed in `datasets/input_inventory.json` into `project/inputs/`; verify them with
   `CHECKSUMS_sha256.csv` (kind = input).
4. Configuration: `configs/run_config.yaml` -> `config/run_config.yaml` (keep `config_overrides` unchanged, the
   run signature above must be reproduced; the driver prints it at start).
5. Full pipeline from scratch: `bash scripts/start.sh` (or `bash scripts/run_foreground.sh`).
   * Dataset preparation: stages `prepare_s2`, `leakage_and_split`, `s4_structures` (rhpy_seq/pipeline.py,
     rhpy_seq/datasets.py, rhpy_seq/labels.py).
   * Training / validation / model selection: stages `train_pass` ... `freeze_prob_smoothing`
     (rhpy_seq/pipeline.py, selection.py, probsmooth.py).  Thresholds, models and the strip-smoothing method are
     chosen on S2 only.
   * Prediction: `s4_predict` (rhpy_seq/predict.py; sequence only).
   * Neighbour lists and rHpy: `neighbour_lists`, `nonredundant`, `rhpy` (rhpy_seq/kaggle_stages.py,
     probsmooth_apply.py, rhpy_compute.py, menv_tables.py).
   * Evaluation: `s4_evaluate`, `compare_rhpy`, `exp1_baselines` ... `exp5_robustness` (src/rhpy_hpc/).
6. Re-use the released checkpoints instead of training: copy `model_checkpoints/*` into
   `project/models/final/` and `fit_report.json` into `project/models/candidates/`, copy `datasets/s2_split.csv`
   into `project/datasets/`, then run.  Training stages detect the frozen bundle and do not retrain.
7. Re-run only the evaluation: `bash scripts/start.sh --redo-from compare_rhpy`.
"""
