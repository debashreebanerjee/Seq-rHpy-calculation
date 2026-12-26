"""Collect every important number, table, list and figure into RESULTS/ and write RESULTS/00_SUMMARY.md.

RESULTS/
  00_SUMMARY.md / 00_SUMMARY.json   chosen models, thresholds, smoothing method, S2-validation + S4 scores,
                                    rHpy headline, experiment highlights, where everything is
  01_model_selection/               frozen selection, thresholds, S2 validation comparisons (AP, F1, MCC, ...)
  02_contact_prediction_S4/         S4 contact metrics (precision, recall, F1, MCC, AP, ROC-AUC, Brier, ECE), CIs
  03_neighbour_lists/               neighbour lists of the evaluation chains (inner 0-4.55 A, strip 4.55-4.75 A,
                                    rHpy1-weighted, per functional group), INDEX of the full lists, schemas
  04_rhpy_comparison/               predicted vs actual rHpy (K11) tables, merged table, summary
  exp1_baselines/ ... exp6_reproducibility/   the paper experiments
  figures/                          every figure
  logs_and_runtime/                 stage status, runtime / memory per stage, sanity checks, unit tests, logs
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd


def _cp(src, dst_dir, name=None):
    src = Path(src)
    if src.exists() and src.is_file():
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir / (name or src.name))
        return True
    return False


def _rj(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else {}


def _rc(p):
    p = Path(p)
    return pd.read_csv(p) if p.exists() and p.stat().st_size > 0 else pd.DataFrame()


EXAMPLE_CHAINS = 25


def _concat_parts(parts, out_path, columns=None):
    """Concatenate parquet parts into one parquet file without loading them all at once."""
    import pyarrow.parquet as pq
    writer, rows = None, 0
    for p in parts:
        t = pq.read_table(p, columns=columns)
        if t.num_rows == 0:
            continue
        if writer is None:
            schema = t.schema
            writer = pq.ParquetWriter(out_path, schema, compression="zstd")
        writer.write_table(t.cast(schema))
        rows += t.num_rows
    if writer is not None:
        writer.close()
    return rows


def _eval_extract(c, out):
    """Neighbour lists / group tables: complete tables where they are compact, examples where they are huge."""
    import pyarrow.parquet as pq
    from rhpy_seq import kaggle_stages as KS
    from rhpy_seq import rhpy_compute as RC
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    # complete per-group rHpy table of ALL predicted chains (one row per functional group)
    gparts = sorted((c.root / KS.RH / f"{RC.FILE_G}_parts").glob("*.parquet"))
    if gparts:
        n = _concat_parts(gparts, out / "ALL_chains_group_rhpy_predicted.parquet")
        made["G_all"] = dict(file="ALL_chains_group_rhpy_predicted.parquet", rows=n)
    # example chains (CSV, human-readable): first EXAMPLE_CHAINS evaluation chains
    ex = sorted(c.eval_chains(required=False))[:EXAMPLE_CHAINS]
    specs = [("A", f"{KS.PS}/{KS.FILES_PS['A']}_parts", "example_chains_inner_neighbours_0_to_4p55.csv.gz"),
             ("B", f"{KS.PS}/{KS.FILES_PS['B']}_parts", "example_chains_strip_neighbours_4p55_to_4p75.csv.gz"),
             ("D", f"{KS.PS}/{KS.FILES_PS['D']}_parts", "example_chains_rhpy1_weighted_neighbours.csv.gz"),
             ("E", f"{KS.PS}/{KS.FILES_PS['E']}_parts", "example_chains_atomwise_neighbour_counts.csv.gz"),
             ("F", f"{KS.RH}/{RC.FILE_F}_parts", "example_chains_group_nonredundant_neighbours.csv.gz")]
    for code, sub, name in specs:
        frames = []
        for p in sorted((c.root / sub).glob("*.parquet")):
            try:
                t = pq.read_table(p, filters=[("chain_uid", "in", ex)]).to_pandas()
            except Exception:
                continue
            if len(t):
                frames.append(t)
        if frames:
            df = pd.concat(frames, ignore_index=True)
            df.to_csv(out / name, index=False, compression="gzip")
            made[code] = dict(file=name, rows=int(len(df)), chains=int(df.chain_uid.nunique()))
    # where the complete lists are
    idx = []
    for f, n in KS.FILES_PS.items():
        d = c.root / KS.PS / f"{n}_parts"
        files = sorted(d.glob("*.parquet"))
        idx.append(dict(file=f, name=n, folder=str(d), parts=len(files),
                        gb=round(sum(x.stat().st_size for x in files) / 1024 ** 3, 3)))
    d = c.root / KS.RH / f"{RC.FILE_F}_parts"
    files = sorted(d.glob("*.parquet"))
    idx.append(dict(file="F", name=RC.FILE_F, folder=str(d), parts=len(files),
                    gb=round(sum(x.stat().st_size for x in files) / 1024 ** 3, 3)))
    pd.DataFrame(idx).to_csv(out / "WHERE_THE_FULL_LISTS_ARE.csv", index=False)
    for p in [c.root / KS.PS / "INDEX_probabilistic_smoothing.csv", c.root / KS.RH / "INDEX_rhpy.csv",
              c.root / KS.PS / "SCHEMA_probabilistic_smoothing.md", c.root / KS.RH / "SCHEMA_rhpy.md",
              c.root / KS.PS / "probabilistic_smoothing_summary.json"]:
        _cp(p, out)
    (out / "README.md").write_text(
        "# Neighbour lists\n\n"
        "* `ALL_chains_group_rhpy_predicted.parquet` -- File G for EVERY predicted S4 chain: one row per functional "
        "group with Hpy_A, Hpy_s, predicted RSA / BF, tHpy, rHpy (and the Gaussian / redundant variants).\n"
        f"* `example_chains_*.csv.gz` -- the atom-level lists of {EXAMPLE_CHAINS} example chains, readable in Excel:\n"
        "  * inner list: predicted 0-4.55 A neighbours, weight 1\n"
        "  * strip list: predicted 4.55-4.75 A neighbours, weight E[w | strip, sequence] (selected S2 smoothing method)\n"
        "  * rhpy1-weighted list: inner + strip with their weights (the rHpy-ready list)\n"
        "  * group non-redundant list: each environment atom once per functional group with its largest weight\n"
        "* The complete atom-level lists of all chains are tens of GB; they stay in the project folder as parquet "
        "parts -- see `WHERE_THE_FULL_LISTS_ARE.csv`, `INDEX_*.csv` and `SCHEMA_*.md`.  Read one chain with e.g.\n"
        "  `pd.read_parquet(folder, filters=[(\"chain_uid\", \"==\", \"12CA_A\")])`.\n\n"
        + "\n".join(f"* {k}: `{v['file']}` -- {v['rows']:,} rows" for k, v in made.items()) + "\n")
    return made


def collect(c):
    R = c.results
    root = c.root
    R.mkdir(parents=True, exist_ok=True)
    # ---- 01 model selection --------------------------------------------------------------------------------------
    d1 = R / "01_model_selection"
    sel = _rj(root / "models" / "final" / "frozen_selection.json")
    ps = _rj(root / "models" / "final" / "probabilistic_smoothing.json")
    for p in [root / "models" / "final" / "frozen_selection.json", root / "models" / "final" / "probabilistic_smoothing.json",
              root / "models" / "candidates" / "fit_report.json", root / "datasets" / "leakage_audit.json"]:
        _cp(p, d1)
    for p in sorted((root / "validation_results").glob("*.csv")):
        _cp(p, d1 / "s2_validation")
    for p in sorted((root / "validation_results" / "probabilistic_smoothing").glob("*.csv")):
        _cp(p, d1 / "s2_validation_strip_smoothing")
    if sel.get("thresholds"):
        pd.DataFrame([dict(threshold=k, value=v) for k, v in sel["thresholds"].items()]).to_csv(
            d1 / "frozen_thresholds.csv", index=False)
    rc = _rc(root / "validation_results" / "residue_model_comparison.csv")
    s2_sel = rc[(rc.model == sel.get("residue_model")) & (rc.probabilities == "cal")] if len(rc) and "model" in rc else rc
    ac = _rc(root / "validation_results" / "atom_system_comparison.csv")
    s2_atom = ac[(ac.atom_model == sel.get("atom_model")) & (ac.probabilities == "cal")] if len(ac) and "atom_model" in ac \
        else ac
    # ---- 02 S4 contacts ------------------------------------------------------------------------------------------
    d2 = R / "02_contact_prediction_S4"
    for p in sorted((root / "s4_test_results").glob("*.csv")) + sorted((root / "s4_test_results").glob("*.json")):
        if not p.name.startswith(("prediction_file_check_cache", "kaggle_prediction_manifest", "hpc_prediction_log",
                                  "prediction_progress_partial")):
            _cp(p, d2)
    s4m = _rc(root / "s4_test_results" / "s4_metrics_by_stratum.csv")
    s4_all = s4m[s4m.stratum == "all"] if len(s4m) else s4m
    # ---- 03 neighbour lists ----------------------------------------------------------------------------------------
    nl = _eval_extract(c, R / "03_neighbour_lists")
    # ---- 04 rHpy comparison ------------------------------------------------------------------------------------------
    d4 = R / "04_rhpy_comparison"
    for p in sorted((root / "rhpy_comparison").glob("*")):
        if p.suffix in (".csv", ".json", ".parquet"):
            _cp(p, d4)
    score = _rj(root / "rhpy_comparison" / "SCORE_SUMMARY.json")
    overall = _rc(root / "rhpy_comparison" / "overall.csv")
    # ---- figures -------------------------------------------------------------------------------------------------
    fd = R / "figures"
    for p in sorted((root / "figures").rglob("*")):
        if p.is_file() and p.suffix in (".png", ".pdf"):
            rel = p.relative_to(root / "figures")
            (fd / rel.parent).mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, fd / rel)
    # ---- logs ---------------------------------------------------------------------------------------------------
    dl = R / "logs_and_runtime"
    for p in [root / "state" / "stages.json", root / "reports" / "hpc_runtime.csv", root / "reports" / "sanity_checks.csv",
              root / "reports" / "unit_tests_output.txt", root / "reports" / "input_inventory.json",
              root / "reports" / "cleanup_log.csv"]:
        _cp(p, dl)
    logs = sorted((root / "logs").glob("pipeline_*.log"), key=lambda p: p.stat().st_mtime)
    for p in logs[-5:]:
        _cp(p, dl / "pipeline_logs")
    # ---- summary ---------------------------------------------------------------------------------------------------
    ex = {n: _rj(R / n / f) for n, f in (("exp1_baselines", "baseline_summary.json"),
                                         ("exp2_leakage", "leakage_summary.json"),
                                         ("exp4_functional_groups", "group_summary.json"),
                                         ("exp5_robustness", "robustness_summary.json"))}
    summary = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"), run_mode=c.S["run_mode"], s4_scope=c.S["s4_scope"],
        run_signature=c.cfg["RUN_SIGNATURE"],
        chosen_models=dict(residue_model=sel.get("residue_model"), atom_model=sel.get("atom_model"),
                           expected_weight_method=sel.get("smoothing_method"),
                           strip_smoothing_method=ps.get("selected_method"),
                           selection_rule=sel.get("selection_rule")),
        thresholds=sel.get("thresholds"),
        s2_validation_selected_residue_model=s2_sel.to_dict("records") if len(s2_sel) else None,
        s2_validation_selected_atom_model=s2_atom.to_dict("records") if len(s2_atom) else None,
        s4_contact_metrics=s4_all.to_dict("records") if len(s4_all) else None,
        rhpy_headline=score.get("headline"), rhpy_headline_ci95=score.get("headline_ci95"),
        rhpy_n=dict(groups=score.get("n_groups_compared"), chains=score.get("n_chains_compared"),
                    pdb_entries=score.get("n_pdb_entries")),
        rhpy_variants=score.get("variants"), neighbour_lists=nl, experiments=ex)
    (R / "00_SUMMARY.json").write_text(json.dumps(summary, indent=1, default=_jd))
    (R / "00_SUMMARY.md").write_text(_markdown(summary, overall, s2_sel, s4_all, R))
    c.log(f"results collected in {R}")
    return dict(results_dir=str(R))


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def _f(v, nd=3):
    try:
        v = float(v)
        return f"{v:.{nd}f}" if np.isfinite(v) else "-"
    except (TypeError, ValueError):
        return "-" if v is None else str(v)


def _ci(v):
    try:
        return f"[{float(v[0]):.3f}, {float(v[1]):.3f}]"
    except (TypeError, ValueError, IndexError):
        return "-"


def _table(df, cols):
    cols = [x for x in cols if x in df.columns]
    if df is None or not len(df) or not cols:
        return "_not available_\n"
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        lines.append("| " + " | ".join(_f(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(lines) + "\n"


def _markdown(s, overall, s2_sel, s4_all, R):
    ch = s["chosen_models"]
    h = s.get("rhpy_headline") or {}
    ci = s.get("rhpy_headline_ci95") or {}
    out = [f"# rHpy from sequence -- results summary\n", f"created {s['created']} | mode `{s['run_mode']}` | "
           f"S4 scope `{s['s4_scope']}` | run signature `{s['run_signature']}`\n",
           "## Chosen models (selected on S2 validation only; S4 never used)\n",
           f"* residue-pair model: **{ch['residue_model']}** | atom-pair model: **{ch['atom_model']}** | "
           f"expected-weight method: **{ch['expected_weight_method']}** | strip-smoothing method (rHpy lists): "
           f"**{ch['strip_smoothing_method']}**",
           f"* rule: {ch.get('selection_rule')}",
           "* thresholds: " + ", ".join(f"{k} = {_f(v, 4)}" for k, v in (s.get("thresholds") or {}).items()) + "\n",
           "## S2 validation -- selected residue model (calibrated)\n",
           _table(s2_sel, ["task", "prevalence", "average_precision", "roc_auc", "threshold", "precision", "recall",
                           "f1", "mcc", "brier", "ece"]),
           "## S4 external test -- contact prediction (frozen thresholds)\n",
           _table(s4_all, ["task", "prevalence", "average_precision_hist", "roc_auc_hist", "frozen_threshold",
                           "precision", "recall", "f1", "mcc", "brier", "ece_20_fixed_bins"]),
           "## Predicted vs actual rHpy (headline = `predicted`)\n",
           f"* n = {s['rhpy_n'].get('groups')} functional groups, {s['rhpy_n'].get('chains')} chains, "
           f"{s['rhpy_n'].get('pdb_entries')} PDB entries",
           f"* Pearson r = **{_f(h.get('pearson_r'))}** (95 % CI {_ci(ci.get('pearson_r_ci95'))}), Spearman = "
           f"{_f(h.get('spearman_rho'))}, R2 = {_f(h.get('R2'))}, MAE = **{_f(h.get('MAE'))}** (95 % CI "
           f"{_ci(ci.get('MAE_ci95'))}), RMSE = {_f(h.get('RMSE'))}, bias = {_f(h.get('bias'))}\n",
           _table(overall, ["variant", "n", "pearson_r", "spearman_rho", "R2", "MAE", "RMSE", "bias"]),
           "Variants starting with `oracle_` or ending in `_actualBF` use structure-derived quantities (diagnostics "
           "only); `cv_calibrated` uses actual values of other folds (never the headline).\n",
           "## Experiments\n"]
    e = s["experiments"]
    e1 = e.get("exp1_baselines") or {}
    if e1:
        out.append(f"* **Exp 1 baselines**: pipeline r = {_f((e1.get('pipeline') or {}).get('pearson_r'))}; best "
                   f"baseline {(e1.get('best_baseline') or {}).get('name')} r = "
                   f"{_f((e1.get('best_baseline') or {}).get('pearson_r'))}; pipeline significantly better (Pearson, "
                   f"paired bootstrap) than: {e1.get('pipeline_significantly_better_pearson_than')}")
    e2 = e.get("exp2_leakage") or {}
    if e2:
        out.append(f"* **Exp 2 leakage**: check status counts {e2.get('status_counts')} (identity method: "
                   f"{e2.get('method')}); see exp2_leakage/leakage_checks.csv and identity_controlled_metrics.csv")
    out.append("* **Exp 3 ablation**: exp3_ablation/ablation_metrics.csv (oracle rows are diagnostics, not deployable)")
    e4 = e.get("exp4_functional_groups") or {}
    if e4:
        out.append(f"* **Exp 4 functional groups**: best {e4.get('best_group')}, worst {e4.get('worst_group')}; "
                   "paper table exp4_functional_groups/TABLE_pipeline_by_group_type.csv")
    e5 = e.get("exp5_robustness") or {}
    if e5:
        out.append(f"* **Exp 5 robustness**: effective sample size {e5.get('effective_sample_size')}; jackknife "
                   f"Pearson range {_ci(e5.get('jackknife_pearson_range'))}")
    out.append("* **Exp 6 reproducibility**: exp6_reproducibility/ (code, checkpoints, configs, environment, checksums)\n")
    out.append("## Where things are\n")
    for p in sorted(x for x in R.iterdir() if x.is_dir()):
        out.append(f"* `{p.name}/` ({sum(1 for _ in p.rglob('*') if _.is_file())} files)")
    return "\n".join(out) + "\n"
