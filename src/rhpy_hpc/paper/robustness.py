"""Experiment 5 -- robustness and generalisation.

Functional groups are nested in chains and PDB entries: ~40,000 groups are NOT ~40,000 independent proteins.
This experiment reports
  * the effective sample size (PDB entries, chains, 30 %-identity clusters) next to the number of groups;
  * PDB-level AND sequence-cluster-level bootstrap CIs of the headline;
  * chain-level metrics (one number per chain; mean / median / IQR) -- each protein counts once;
  * performance by chain length, maximum identity to the training data, structural quality (resolution,
    experimental method), protein class (RCSB keywords) and family (Pfam), predicted RSA;
  * sensitivity to sequence identity: the headline recomputed after removing chains above an identity threshold;
  * leave-one-PDB-out jackknife (how much any single protein drives the result);
  * how the CI width shrinks with more independent proteins (sub-sampling), to plan additional MENV calculations.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import common as C
from . import metrics as MX

LEN_BINS = [0, 100, 200, 300, 500, 100000]
LEN_LABELS = ["<100", "100-199", "200-299", "300-499", ">=500"]
RES_BINS = [0, 1.5, 2.0, 2.5, 3.0, 100]
RES_LABELS = ["<=1.5 A", "1.5-2.0 A", "2.0-2.5 A", "2.5-3.0 A", ">3.0 A"]


def _meta_columns(c, m):
    from .. import rcsb_meta
    meta = rcsb_meta.load(c.root / "derived" / "rcsb_metadata.json") or {}
    E = meta.get("entries", {})
    s4 = c.K.s4.set_index("chain_uid")
    rows = []
    for u in m.chain_uid.astype(str).unique():
        pid, ch = str(s4.at[u, "pdb_id"]).upper(), str(s4.at[u, "chain_id"])
        e = E.get(pid, {})
        cm = (e.get("chains") or {}).get(ch, {}) or {}
        rows.append(dict(chain_uid=u, resolution=e.get("resolution"), exp_method=e.get("method"),
                         keywords=e.get("keywords"), title=e.get("title"),
                         pfam=";".join(cm.get("pfam", [])) or None, pfam_names=";".join(cm.get("pfam_names", [])) or None,
                         organism=";".join(cm.get("organism", [])) or None))
    return pd.DataFrame(rows), bool(E)


def _top(series, n=8):
    vc = series.fillna("unknown").value_counts()
    keep = set(vc.index[:n])
    return series.fillna("unknown").map(lambda v: v if v in keep else "other")


def per_chain(m, cols):
    from scipy.stats import spearmanr
    rows = []
    Y = m.rhpy_actual.to_numpy(float)
    XS = {col: m[col].to_numpy(float) for col in cols.values()}
    pdb, ln = m.pdb_id.astype(str).to_numpy(), m.length.to_numpy()
    for u, idx in m.groupby("chain_uid", observed=True, sort=True).indices.items():
        r = dict(chain_uid=str(u), pdb_id=pdb[idx[0]], n_groups=len(idx), length=int(ln[idx[0]]))
        y = Y[idx]
        for lab, col in cols.items():
            x = XS[col][idx]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 5 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
                r[f"{col}__pearson"] = float(np.corrcoef(x[ok], y[ok])[0, 1])
                r[f"{col}__spearman"] = float(spearmanr(x[ok], y[ok]).correlation)
            if ok.any():
                r[f"{col}__MAE"] = float(np.abs(x[ok] - y[ok]).mean())
                r[f"{col}__bias"] = float((x[ok] - y[ok]).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def run(c):
    E = c.S["experiments"]
    seed, nb, nbs = int(E["seed"]), int(E["n_boot"]), int(E["n_boot_spearman"])
    d = C.out_dir(c, "exp5_robustness")
    m, meta = C.load_methods(c, C.eval_table(c))
    ident = c.root / "derived" / "eval_chain_identity.csv"
    if ident.exists():
        idt = pd.read_csv(ident).set_index("chain_uid")
        for col in ("max_identity_train", "identity_bin_train", "eval_cluster_30"):
            m[col] = C.map_chain(m, idt[col].to_dict())
    else:
        m["max_identity_train"], m["identity_bin_train"] = np.nan, "unknown"
        m["eval_cluster_30"] = m.chain_uid.astype(str)
    m["eval_cluster_30"] = pd.Series(m.eval_cluster_30).fillna("singleton").astype(str).astype("category").to_numpy()
    md, have_meta = _meta_columns(c, m)
    mdi = md.set_index("chain_uid")
    for col in ("resolution", "exp_method", "keywords", "pfam_names"):
        m[col] = C.map_chain(m, mdi[col].to_dict(), default=None)
    m["resolution"] = pd.to_numeric(pd.Series(m.resolution), errors="coerce").to_numpy(np.float64)
    m["length_bin"] = pd.cut(m.length, LEN_BINS, labels=LEN_LABELS, right=False).astype(str)
    m["resolution_bin"] = pd.cut(m.resolution, RES_BINS, labels=RES_LABELS).astype(str)
    m.loc[np.isnan(m.resolution), "resolution_bin"] = "not reported / unknown"
    m["protein_class"] = C.map_chain(m, dict(zip(md.chain_uid, _top(md.keywords.astype("string").str.upper()
                                                                      .str.split(",").str[0].str.strip(), 12))))
    m["pfam_family"] = C.map_chain(m, dict(zip(md.chain_uid, _top(md.pfam_names.astype("string").str.split(";")
                                                                    .str[0], 12))))
    m["exp_method"] = pd.Series(m.exp_method).fillna("unknown").to_numpy()
    m["pred_rsa_bin"] = pd.cut(m.rsa_pred_clipped.astype(float), [-0.01, 0.05, 0.2, 0.4, 0.6, 1.0],
                               labels=["0-0.05", "0.05-0.2", "0.2-0.4", "0.4-0.6", "0.6-1"]).astype(str)
    cols = {"PIPELINE (sequence only)": "rhpy", "null rHpy = 1": "rhpy_null"}
    for col in ("bl_aa_group_mean", "bl_rf_seq_rsa", "lrn_full"):
        if col in m and np.isfinite(m[col].astype(float)).any():
            cols[meta.get(col, col)] = col
    # ---- effective sample size + two bootstrap levels --------------------------------------------------------
    ess = dict(functional_groups=int(len(m)), chains=int(m.chain_uid.nunique()), pdb_entries=int(m.pdb_id.nunique()),
               identity_clusters_30=int(m.eval_cluster_30.nunique()))
    lvl = []
    for unit, gcol in (("PDB entry", "pdb_id"), ("30% identity cluster", "eval_cluster_30"), ("chain", "chain_uid")):
        for lab, col in cols.items():
            s = MX.score(m[col], m.rhpy_actual, m[gcol], nb, None, seed)
            lvl.append(dict(bootstrap_unit=unit, method=lab, column=col, **s))
    lv = pd.DataFrame(lvl)
    lv.to_csv(d / "headline_by_bootstrap_unit.csv", index=False)
    # ---- chain level ------------------------------------------------------------------------------------------
    pc = per_chain(m, cols)
    pc = pc.merge(md, on="chain_uid", how="left")
    if ident.exists():
        pc = pc.merge(idt[["max_identity_train", "eval_cluster_30"]].reset_index(), on="chain_uid", how="left")
    pc.to_csv(d / "per_chain_metrics.csv", index=False)
    chain_summary = []
    for lab, col in cols.items():
        for k in ("pearson", "spearman", "MAE", "bias"):
            v = pc.get(f"{col}__{k}")
            if v is None or v.notna().sum() == 0:
                continue
            v = v.dropna()
            chain_summary.append(dict(method=lab, metric=f"per-chain {k}", n_chains=int(len(v)), mean=float(v.mean()),
                                      median=float(v.median()), q25=float(v.quantile(.25)), q75=float(v.quantile(.75))))
    pd.DataFrame(chain_summary).to_csv(d / "chain_level_summary.csv", index=False)
    # ---- strata ---------------------------------------------------------------------------------------------
    strata = ["length_bin", "identity_bin_train", "resolution_bin", "exp_method", "protein_class", "pfam_family",
              "pred_rsa_bin"]
    allst = []
    for s in strata:
        if m[s].nunique() < 1:
            continue
        tb = MX.table(m, cols, by=s, n_boot=nb, n_boot_spearman=0, seed=seed, min_rows=20)
        if len(tb):
            tb = tb.rename(columns={s: "stratum_value"})
            tb.insert(0, "stratum", s)
            allst.append(tb)
    st = pd.concat(allst, ignore_index=True) if allst else pd.DataFrame()
    st.to_csv(d / "metrics_by_stratum.csv", index=False)
    # ---- identity sensitivity --------------------------------------------------------------------------------
    sens = []
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01):
        sub = m[m.max_identity_train.fillna(0) < t]
        if sub.chain_uid.nunique() < 2:
            continue
        for lab, col in cols.items():
            s = MX.score(sub[col], sub.rhpy_actual, sub.pdb_id, nb, None, seed)
            sens.append(dict(max_identity_below=t, method=lab, column=col, n_chains=int(sub.chain_uid.nunique()), **s))
    sens = pd.DataFrame(sens)
    sens.to_csv(d / "identity_sensitivity.csv", index=False)
    # ---- jackknife ----------------------------------------------------------------------------------------------
    jk = MX.jackknife_by_group(m.rhpy, m.rhpy_actual, m.pdb_id).rename(columns={"left_out": "left_out_pdb"})
    jk.to_csv(d / "leave_one_pdb_out.csv", index=False)
    # ---- CI width vs number of proteins (planning more MENV calculations) -------------------------------------
    rng = np.random.default_rng(seed)
    x_, y_, g_ = MX._clean(m.rhpy, m.rhpy_actual, m.pdb_id)
    Mg, _, _ = MX.suff(x_, y_, g_)
    G = len(Mg)
    plan = []
    for n in sorted({max(3, int(f * G)) for f in (0.05, 0.1, 0.25, 0.5, 0.75, 1.0)} - {0}):
        widths = []
        for rep_ in range(20 if n < G else 1):
            pick = rng.choice(G, n, replace=False) if n < G else np.arange(G)
            W = MX.boot_weights(n, 300, seed + rep_)
            r = MX.from_suff(W @ Mg[pick])["pearson_r"]
            r = r[np.isfinite(r)]
            if len(r):
                widths.append(np.percentile(r, 97.5) - np.percentile(r, 2.5))
        if widths:
            plan.append(dict(n_pdb_entries=n, mean_ci95_width_pearson=float(np.mean(widths))))
    plan = pd.DataFrame(plan)
    if len(plan) >= 2:
        # CI width ~ a / sqrt(n): extrapolate
        a = float(np.mean(plan.mean_ci95_width_pearson * np.sqrt(plan.n_pdb_entries)))
        for n in sorted({100, 200, 400, 1000, 2 * G} - set(plan.n_pdb_entries)):
            plan = pd.concat([plan, pd.DataFrame([dict(n_pdb_entries=n, mean_ci95_width_pearson=a / np.sqrt(n),
                                                      note="extrapolated (width ~ 1/sqrt(n))")])], ignore_index=True)
    plan.to_csv(d / "ci_width_vs_number_of_proteins.csv", index=False)
    _figures(m, pc, sens, st, d)
    summ = dict(effective_sample_size=ess, rcsb_metadata=have_meta,
                headline_pdb_vs_cluster_bootstrap=lv[lv.column == "rhpy"][["bootstrap_unit", "pearson_r", "pearson_r_lo",
                                                                           "pearson_r_hi", "MAE"]].to_dict("records"),
                jackknife_pearson_range=[float(jk.pearson_r.min()), float(jk.pearson_r.max())] if len(jk) else None,
                recommendation=("add more independent protein chains (different PDB entries, < 30 % identity to "
                                "each other and to S2): see ci_width_vs_number_of_proteins.csv"))
    (d / "robustness_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    C.write_readme(d, "Experiment 5 - robustness and generalisation", [
        f"* effective sample size: {ess}",
        "* `headline_by_bootstrap_unit.csv` -- headline with CIs from resampling PDB entries, 30 % identity "
        "clusters, and chains.",
        "* `per_chain_metrics.csv`, `chain_level_summary.csv` -- one value per protein chain (each protein counts once).",
        "* `metrics_by_stratum.csv` -- by length, identity to training, resolution, experimental method, protein "
        "class (RCSB keywords), Pfam family, predicted RSA.",
        "* `identity_sensitivity.csv` -- headline after removing chains at / above each identity to training.",
        "* `leave_one_pdb_out.csv` -- jackknife: influence of each protein.",
        "* `ci_width_vs_number_of_proteins.csv` -- how many more MENV-annotated proteins are needed for a target CI width.",
        "* RCSB metadata " + ("available." if have_meta else "NOT available (resolution / class / Pfam strata are "
                                                            "'unknown'; run bash scripts/prefetch.sh when online)."),
    ])
    c.log(f"Experiment 5: {ess}")
    return summ


def _figures(m, pc, sens, st, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if "rhpy__pearson" in pc:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        axs[0].hist(pc["rhpy__pearson"].dropna(), bins=25, color="#55A868")
        axs[0].set_xlabel("per-chain Pearson r (pipeline)")
        axs[0].set_ylabel("chains")
        if "max_identity_train" in pc:
            axs[1].scatter(pc.max_identity_train, pc["rhpy__pearson"], s=18)
            axs[1].set_xlabel("max identity to training data")
            axs[1].set_ylabel("per-chain Pearson r")
            axs[1].axvline(0.3, color="0.5", ls="--", lw=1)
        fig.tight_layout()
        fig.savefig(d / "per_chain_r.png", dpi=200)
        plt.close(fig)
    if len(sens):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for me, g in sens.groupby("method"):
            ax.errorbar(g.max_identity_below.clip(upper=1.0), g.pearson_r,
                        yerr=[np.nan_to_num(g.pearson_r - g.get("pearson_r_lo", g.pearson_r)),
                              np.nan_to_num(g.get("pearson_r_hi", g.pearson_r) - g.pearson_r)],
                        marker="o", capsize=3, label=me)
        ax.set_xlabel("chains kept: max identity to training below")
        ax.set_ylabel("Pearson r (PDB-bootstrap 95 % CI)")
        ax.legend(fontsize=7)
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(d / "identity_sensitivity.png", dpi=200)
        plt.close(fig)
    if len(st):
        p = st[st.column == "rhpy"]
        for s, g in p.groupby("stratum"):
            fig, ax = plt.subplots(figsize=(7, 3.5))
            v = g.pearson_r.to_numpy(float)
            err = [np.nan_to_num(v - g.get("pearson_r_lo", g.pearson_r).to_numpy(float)).clip(0),
                   np.nan_to_num(g.get("pearson_r_hi", g.pearson_r).to_numpy(float) - v).clip(0)]
            ax.bar(g.stratum_value.astype(str), v, yerr=err, capsize=3, color="#4C72B0")
            for i, n in enumerate(g.n):
                ax.text(i, 0.02, f"n={n}", ha="center", fontsize=7, rotation=90, color="white")
            ax.set_ylabel("Pearson r (pipeline)")
            ax.set_title(s)
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            fig.tight_layout()
            fig.savefig(d / f"by_{s}.png", dpi=200)
            plt.close(fig)
