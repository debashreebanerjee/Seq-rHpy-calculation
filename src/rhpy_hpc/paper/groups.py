"""Experiment 4 -- functional-group-level evaluation.

For every functional-group type (MENV codes: AM, HP, RS, PH, CM, CO, ...) and every method: sample count
(groups, chains, PDB entries), Pearson r, Spearman rho, MAE, RMSE, bias, R^2, each with a PDB-bootstrap 95 % CI.
Also by residue type and by (residue, group).  Methods: the pipeline, the strongest baselines of Experiment 1,
the learned full model of Experiment 3, the null model, and (clearly labelled) the oracle diagnostics.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import common as C
from . import metrics as MX


def _methods(m, meta):
    out = {"PIPELINE (sequence only)": "rhpy", "null rHpy = 1": "rhpy_null"}
    for col in ("bl_group_mean", "bl_aa_group_mean", "bl_rf_seq_rsa", "bl_xgb_seq", "bl_nn_esm", "lrn_full"):
        if col in m and np.isfinite(m[col].astype(float)).any():
            out[meta.get(col, col)] = col
    for col, lab in (("rhpy_pred_hpya_actual_bf", "ORACLE: predicted contacts + actual BF"),
                     ("rhpy_oracle", "ORACLE: true contacts + predicted BF")):
        if col in m and np.isfinite(m[col].astype(float)).any():
            out[lab] = col
    return out


def run(c):
    E = c.S["experiments"]
    seed, nb, nbs = int(E["seed"]), int(E["n_boot"]), int(E["n_boot_spearman"])
    d = C.out_dir(c, "exp4_functional_groups")
    m, meta = C.load_methods(c, C.eval_table(c))
    meth = _methods(m, meta)
    by_group = MX.table(m, meth, by="group_code", n_boot=nb, n_boot_spearman=nbs, seed=seed, min_rows=5)
    by_group.to_csv(d / "metrics_by_group_type_all_methods.csv", index=False)
    by_res = MX.table(m, meth, by="res_aa", n_boot=nb, n_boot_spearman=0, seed=seed, min_rows=5)
    by_res.to_csv(d / "metrics_by_residue_type_all_methods.csv", index=False)
    by_rg = MX.table(m, {"PIPELINE (sequence only)": "rhpy"}, by=["res_aa", "group_code"], n_boot=nb,
                     n_boot_spearman=0, seed=seed, min_rows=5)
    by_rg.to_csv(d / "metrics_by_residue_and_group_pipeline.csv", index=False)
    # paper table: pipeline per group type, formatted "value [lo, hi]"
    p = by_group[by_group.column == "rhpy"].copy()
    paper = pd.DataFrame({
        "group_type": p.group_code, "n_groups": p.n, "n_chains": p.n_chains, "n_pdb": p.n_groups,
        "pearson_r [95% CI]": [MX.fmt_ci(r, "pearson_r") for r in p.to_dict("records")],
        "spearman_rho [95% CI]": [MX.fmt_ci(r, "spearman_rho") for r in p.to_dict("records")],
        "MAE [95% CI]": [MX.fmt_ci(r, "MAE") for r in p.to_dict("records")],
        "RMSE [95% CI]": [MX.fmt_ci(r, "RMSE") for r in p.to_dict("records")],
        "bias [95% CI]": [MX.fmt_ci(r, "bias") for r in p.to_dict("records")],
    }).sort_values("n_groups", ascending=False)
    paper.to_csv(d / "TABLE_pipeline_by_group_type.csv", index=False)
    # actual / predicted spread per group (a low r can simply mean a narrow actual range)
    spread = m.groupby("group_code", observed=True).agg(n=("rhpy_actual", "size"), actual_mean=("rhpy_actual", "mean"),
                                         actual_sd=("rhpy_actual", "std"), predicted_mean=("rhpy", "mean"),
                                         predicted_sd=("rhpy", "std")).reset_index()
    spread.to_csv(d / "value_spread_by_group_type.csv", index=False)
    # paired: pipeline vs best baseline per group type
    rows = []
    others = [col for col in meth.values() if col not in ("rhpy",) and not col.startswith("rhpy_")]
    for g, gg in m.groupby("group_code", observed=True):
        for col in others:
            r = MX.paired_delta(gg.rhpy, gg[col], gg.rhpy_actual, gg.pdb_id, nb, seed)
            rows.append(dict(group_code=g, versus=meta.get(col, col), column=col, **r))
    pd.DataFrame(rows).to_csv(d / "pipeline_minus_method_by_group_paired.csv", index=False)
    _figure(by_group, d / "pearson_by_group_type.png", "pearson_r", "Pearson r")
    _figure(by_group, d / "bias_by_group_type.png", "bias", "bias (predicted - actual)")
    _figure(by_group, d / "mae_by_group_type.png", "MAE", "MAE")
    best = p.sort_values("pearson_r", ascending=False)
    summ = dict(groups=p.group_code.tolist(), best_group=best.group_code.iloc[0] if len(best) else None,
                worst_group=best.group_code.iloc[-1] if len(best) else None,
                methods=list(meth))
    (d / "group_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    C.write_readme(d, "Experiment 4 - functional-group-level evaluation", [
        "* `TABLE_pipeline_by_group_type.csv` -- the paper table: per group type n (groups / chains / PDB entries), "
        "Pearson, Spearman, MAE, RMSE, bias with PDB-bootstrap 95 % CIs.",
        "* `metrics_by_group_type_all_methods.csv` -- the same for every method (baselines, learned, null, oracle).",
        "* `metrics_by_residue_type_all_methods.csv`, `metrics_by_residue_and_group_pipeline.csv` -- finer strata.",
        "* `pipeline_minus_method_by_group_paired.csv` -- per group type, paired bootstrap of pipeline minus method.",
        "* `value_spread_by_group_type.csv` -- SD of the actual values per group (a narrow range limits r).",
        "* Figures: Pearson / MAE / bias by group type with 95 % CIs.",
    ])
    c.log(f"Experiment 4: {len(p)} group types; best {summ['best_group']}, worst {summ['worst_group']}")
    return summ


def _figure(tab, path, k, lab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = tab.dropna(subset=[k])
    groups = (t[t.column == "rhpy"].sort_values("n", ascending=False).group_code.tolist())
    meths = list(dict.fromkeys(t.method))
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(groups) * max(1, len(meths)) / 3), 4.5))
    w = 0.8 / len(meths)
    cmap = plt.get_cmap("tab10")
    for j, me in enumerate(meths):
        s = t[t.method == me].set_index("group_code").reindex(groups)
        if s[k].notna().sum() == 0:
            continue
        v = np.nan_to_num(s[k].to_numpy(float))
        err = None
        if f"{k}_lo" in s:
            err = [np.clip(v - s[f"{k}_lo"].to_numpy(float), 0, None), np.clip(s[f"{k}_hi"].to_numpy(float) - v, 0, None)]
            err = [np.nan_to_num(e) for e in err]
        color = "#C44E52" if s.column.dropna().eq("rhpy").any() else cmap(j % 10)
        ax.bar(np.arange(len(groups)) + j * w - 0.4 + w / 2, v, w, yerr=err, capsize=2, label=me, color=color,
               alpha=0.5 if "ORACLE" in me else 1.0)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_xlabel("functional group type (MENV code)")
    ax.set_ylabel(lab)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(str(path).replace(".png", ".pdf"))
    plt.close(fig)
