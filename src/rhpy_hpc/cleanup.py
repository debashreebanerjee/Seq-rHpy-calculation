"""Disk clean-up: intermediate .npz (and other per-chain) files are deleted as soon as no later stage reads them.

Who reads what (verified against the rhpy_seq source):

  file                                             written by           last reader
  -----------------------------------------------  -------------------  -----------------------------------------
  pdb_ground_truth/structures/*.pdb.gz|cif.gz      prepare_s2 / s4_str  build_labels (same stages)
  pdb_ground_truth/S2/*.npz        (S2 labels)     prepare_s2           train_pass, validation_pass, probsmooth freeze
  esm_features/train_samples/*.npz (ESM samples)   train_pass           fit_* stages, probsmooth freeze
  validation_results/chains/*.npz                  validation_pass      select_and_freeze, figures, probsmooth freeze
  s4_test_results/predictions/*.npz                s4_predict           s4_evaluate, neighbour_lists, sanity
  s4_neighbourlists/chains/*.parquet               s4_predict           s4_evaluate, neighbour_lists, legacy export
  pdb_ground_truth/S4/*.npz        (S4 labels)     s4_structures        s4_evaluate, neighbour_lists (PDB numbering),
                                                                        oracle
So
  * cleanup_s2   runs right after `freeze_prob_smoothing` (+ S2 figures) and removes the first four groups;
  * cleanup_final runs after every evaluation / experiment and removes the S4 per-chain files.
Files of the chains that have actual rHpy values are kept (small) when cleanup.keep_eval_chain_files is true.
Every deleted file is listed (path, bytes, reason, time) in project/reports/cleanup_log.csv, and a marker
project/state/CLEANED_<step>.json records what was removed so the driver never expects those files again.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from rhpy_seq.io_utils import safe_name


def _size(p):
    try:
        return p.stat().st_size
    except OSError:
        return 0


def delete_files(paths, reason, project_root, log, dry_run=False):
    rows, total = [], 0
    for p in paths:
        p = Path(p)
        if not p.is_file():
            continue
        b = _size(p)
        if not dry_run:
            try:
                p.unlink()
            except OSError as exc:
                log(f"cleanup: could not delete {p}: {exc}")
                continue
        rows.append(dict(path=str(p.relative_to(project_root)) if str(p).startswith(str(project_root)) else str(p),
                         bytes=b, reason=reason, deleted_at=time.strftime("%Y-%m-%d %H:%M:%S"), dry_run=dry_run))
        total += b
    if rows:
        lp = Path(project_root) / "reports" / "cleanup_log.csv"
        lp.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(lp, mode="a", header=not lp.exists(), index=False)
    log(f"cleanup [{reason}]: {len(rows)} file(s), {total / 1024 ** 3:.2f} GB {'(dry run)' if dry_run else 'freed'}")
    return len(rows), total


def _marker(project_root, step, info):
    p = Path(project_root) / "state" / f"CLEANED_{step}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(info, at=time.strftime("%Y-%m-%d %H:%M:%S")), indent=2, default=str))


def is_cleaned(project_root, step):
    return (Path(project_root) / "state" / f"CLEANED_{step}.json").exists()


def cleanup_s2(cfg, log, keep_pdb_ids=(), dry_run=False):
    """After the contact models and the strip smoothing are frozen."""
    root = Path(cfg["PROJECT_ROOT"])
    need = [root / "models" / "final" / "frozen_bundle.joblib",
            root / "models" / "final" / "probabilistic_smoothing_bundle.joblib",
            root / "models" / "final" / "probabilistic_smoothing.json"]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise RuntimeError(f"refusing to clean S2 files: frozen models missing {missing}")
    keep = {str(k).upper() for k in keep_pdb_ids}
    summary = {}
    groups = {
        "s2_esm_training_samples": sorted((root / "esm_features" / "train_samples").glob("*.npz")),
        "s2_validation_chain_files": sorted((root / "validation_results" / "chains").glob("*.npz")),
        "s2_structure_labels": sorted((root / "pdb_ground_truth" / "S2").glob("*.npz")),
        "downloaded_structures_not_needed": [p for p in sorted((root / "pdb_ground_truth" / "structures").glob("*"))
                                             if p.is_file() and p.name.split(".")[0].upper() not in keep],
    }
    for reason, files in groups.items():
        n, b = delete_files(files, reason, root, log, dry_run)
        summary[reason] = dict(files=n, gb=round(b / 1024 ** 3, 3))
    if not dry_run:
        _marker(root, "s2", summary)
    return summary


def cleanup_s4(cfg, log, keep_chain_uids=(), keep_pdb_ids=(), dry_run=False, legacy_parts=False):
    """At the very end: S4 per-chain prediction files, S4 labels and structure files."""
    root = Path(cfg["PROJECT_ROOT"])
    keep_stems = {safe_name(u) for u in keep_chain_uids}
    keep_pdb = {str(k).upper() for k in keep_pdb_ids}

    def stem(p):
        n = p.name
        for suf in (".meta.json", ".npz", ".parquet"):
            if n.endswith(suf):
                return n[: -len(suf)]
        return n
    groups = {
        "s4_residue_pair_predictions": [p for p in sorted((root / "s4_test_results" / "predictions").glob("*.npz"))
                                        if stem(p) not in keep_stems],
        "s4_atom_pair_chain_files": [p for p in sorted((root / "s4_neighbourlists" / "chains").glob("*.parquet"))
                                     if stem(p) not in keep_stems],
        "s4_structure_labels": [p for p in sorted((root / "pdb_ground_truth" / "S4").glob("*.npz"))
                                if stem(p) not in keep_stems],
        "downloaded_structures": [p for p in sorted((root / "pdb_ground_truth" / "structures").glob("*"))
                                  if p.is_file() and p.name.split(".")[0].upper() not in keep_pdb],
    }
    if legacy_parts:
        groups["legacy_export_parts"] = sorted((root / "s4_neighbourlists").glob("*_parts/*"))
    summary = {}
    for reason, files in groups.items():
        n, b = delete_files(files, reason, root, log, dry_run)
        summary[reason] = dict(files=n, gb=round(b / 1024 ** 3, 3))
    if not dry_run:
        _marker(root, "s4", dict(summary, kept_chains=sorted(keep_chain_uids)))
    return summary


def disk_usage_table(project_root):
    root = Path(project_root)
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        tot = n = 0
        for f in d.rglob("*"):
            if f.is_file():
                tot += _size(f)
                n += 1
        rows.append(dict(folder=d.name, files=n, gb=round(tot / 1024 ** 3, 3)))
    return pd.DataFrame(rows).sort_values("gb", ascending=False)
