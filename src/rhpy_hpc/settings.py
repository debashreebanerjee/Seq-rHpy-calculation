"""Load config/run_config.yaml (deep-merged onto defaults) and resolve paths."""
from __future__ import annotations

import copy
import os
from pathlib import Path

HOME = Path(os.environ.get("RHPY_HOME") or Path(__file__).resolve().parents[2])

DEFAULTS = {
    "project_dir": "project",
    "results_dir": "RESULTS",
    "inputs_dir": "inputs",
    "run_mode": "full",
    "config_overrides": {"SEED": 42, "R_INNER": 4.55, "R_OUTER": 4.75, "SWITCH_FUNCTION": "charmm_cubic"},
    "inputs": {"s4_fasta": "auto", "menv_docx": "auto", "s2_id_list": "auto",
               "rsa_json": "rsa_predictions_raw.json", "actual_rhpy_json": "menv_results.json",
               "actual_rhpy_table": None, "actual_rhpy_columns": None, "menv_run_summary": "auto"},
    "s4_scope": "all",
    "rhpy_options": {"RHPY_EXCLUDE": "residue", "RHPY_FOLD_POLAR_H": True, "RHPY_FOLD_MISSING_OXT": True,
                     "RHPY_TERMINI": True},
    "stages": {"legacy_export": False, "oracle": True, "esm_embedding_baseline": True, "rcsb_metadata": True,
               "sanity_and_unit_tests": True},
    "experiments": {"n_boot": 1000, "n_boot_spearman": 300, "cv_folds": 5, "identity_threshold": 0.30,
                    "identity_coverage": 0.50, "near_duplicate_identity": 0.95, "rf_trees": 300, "max_train_rows": 500000, "seed": 42},
    "cleanup": {"enabled": True, "s2_intermediates_after_freeze": True, "s4_intermediates_at_end": True,
                "keep_eval_chain_files": False, "delete_esm_embeddings_after_use": True,
                "delete_legacy_export_parts": False},
    "job": {"min_minutes_for_fit_stage": 0, "stop_margin_minutes": 15},
    "parallel": {"cpus": "auto", "ram_gb": "auto", "threads_per_esm_worker": 4, "esm_workers": "auto",
                 "max_long_jobs": "auto", "cpu_workers": "auto"},
}


def _merge(base, new):
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path=None):
    import yaml
    path = path or os.environ.get("RHPY_CONFIG")
    path = Path(path) if path else HOME / "config" / "run_config.yaml"
    if not path.is_absolute() and not path.exists():
        path = HOME / path
    user = {}
    if path.exists():
        with open(path) as f:
            user = yaml.safe_load(f) or {}
    S = _merge(DEFAULTS, user)
    S["_config_file"] = str(path)
    S["_home"] = str(HOME)
    S["project_root"] = str(_abs(S["project_dir"]))
    S["results_root"] = str(_abs(S["results_dir"]))
    S["inputs_root"] = str(_abs(S["inputs_dir"]))
    if S["s4_scope"] not in ("all", "with_actual_rhpy"):
        raise ValueError("s4_scope must be 'all' or 'with_actual_rhpy'")
    return S


def _abs(p):
    p = Path(os.path.expandvars(os.path.expanduser(str(p))))
    return p if p.is_absolute() else (HOME / p)
