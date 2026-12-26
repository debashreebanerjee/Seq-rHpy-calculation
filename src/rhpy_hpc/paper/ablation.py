"""Experiment 3 -- ablation study.

rHpy = (BF * Hpy_A + (1 - BF) * Hpy_s) / Hpy_s has two predicted ingredients: Hpy_A (from the predicted
neighbour lists = structural neighbourhood) and BF (burial, from predicted RSA).  Two families of ablations:

A. Physics (deployable, NO rHpy labels; every replacement value is a type mean of PREDICTED values, cross-fitted
   over the Experiment-1 folds, so no chain contributes to its own replacement value):
     phys_sequence_only      rHpy replaced by the mean PREDICTED rHpy of the (amino acid, group) type
     phys_neighbours_only    predicted Hpy_A, BF replaced by the mean predicted BF of the (amino acid, group) type
     phys_burial_only        predicted BF, Hpy_A replaced by the mean predicted Hpy_A of the (amino acid, group) type
     phys_full               predicted Hpy_A + predicted BF          (= the pipeline, headline)
B. Learned (LightGBM, same grouped CV as Experiment 1): sequence features; + neighbour features (Hpy_A, counts);
   + burial (predicted RSA); full; full + physics rHpy as a feature (stacked).
C. ORACLE diagnostics (NOT deployable -- use structure-derived quantities; upper bounds / error decomposition):
     oracle_pred_contacts_actual_BF   predicted Hpy_A with the ACTUAL buried fraction
     oracle_true_contacts_pred_BF     true contacts (S4 structure, same 4.55/4.75 A scheme) with predicted BF
     oracle_true_contacts_actual_BF   true contacts and actual BF (ceiling of the fixed-cutoff scheme)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import common as C
from . import metrics as MX

PHYS = {
    "phys_sequence_only": "Physics: sequence only (type mean of predicted rHpy)",
    "phys_neighbours_only": "Physics: + predicted neighbours (Hpy_A), BF = type mean",
    "phys_burial_only": "Physics: + predicted burial (BF), Hpy_A = type mean",
    "rhpy": "Physics FULL = pipeline (predicted Hpy_A + predicted BF)",
}
ORACLE = {
    "rhpy_pred_hpya_actual_bf": "ORACLE: predicted contacts + ACTUAL BF",
    "rhpy_oracle": "ORACLE: TRUE contacts + predicted BF",
    "rhpy_oracle_actual_bf": "ORACLE: TRUE contacts + ACTUAL BF",
}
LEARNED = {
    "lrn_seq": "Learned (CV): sequence features",
    "lrn_seq_nbr": "Learned (CV): sequence + predicted neighbours",
    "lrn_seq_bf": "Learned (CV): sequence + predicted burial",
    "lrn_full": "Learned (CV): sequence + neighbours + burial",
    "lrn_full_stacked": "Learned (CV): full + physics rHpy as feature",
}


def cross_fitted_type_means(m, fold):
    """For the rows of every fold: mean PREDICTED Hpy_A, BF and rHpy per (amino acid, group index), computed from
    the predictions of the chains in the OTHER folds (label-free; no value of a chain is used for itself)."""
    keys = ["res_aa", "group_index"]
    base = pd.DataFrame({"res_aa": m.res_aa.astype(str).to_numpy(), "group_index": m.group_index.to_numpy(),
                         "hpya": m.hpya.to_numpy(np.float64), "bf": m.buried_fraction.to_numpy(np.float64),
                         "rhpy": m.rhpy.to_numpy(np.float64)})
    out = {k: np.full(len(m), np.nan) for k in ("hpya", "bf", "rhpy")}
    tables = []
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        tm = base[tr].groupby(keys)[["hpya", "bf", "rhpy"]].mean().reset_index()
        j = base.loc[te, keys].merge(tm, on=keys, how="left")
        for k in out:
            out[k][te] = j[k].to_numpy()
        tables.append(tm.assign(fold=int(f)))
    return out, pd.concat(tables, ignore_index=True)


def _lgbm(seed):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=600, num_leaves=31, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, min_child_samples=20, n_jobs=C.n_workers(), random_state=seed,
                         verbosity=-1)


def run(c):
    E = c.S["experiments"]
    seed, nb, nbs = int(E["seed"]), int(E["n_boot"]), None
    d = C.out_dir(c, "exp3_ablation")
    m, _ = C.load_methods(c, C.eval_table(c))
    if "cv_fold" in m and pd.notna(m.cv_fold).all():
        fold = np.asarray(m.cv_fold).astype(int)
    else:
        ident = c.root / "derived" / "eval_chain_identity.csv"
        clu = pd.read_csv(ident).set_index("chain_uid").eval_cluster_30.to_dict() if ident.exists() else {}
        fold, _, _ = C.cv_folds(m, clu, int(E["cv_folds"]), seed)
    tm, tm_table = cross_fitted_type_means(m, fold)
    tm_table.to_csv(d / "type_means_cross_fitted.csv", index=False)
    tinfo = "type means of PREDICTED values, cross-fitted over the Experiment-1 folds (other folds only)"
    hs = m.hpy_s.to_numpy(np.float64)
    hp, bf = m.hpya.to_numpy(np.float64), m.buried_fraction.to_numpy(np.float64)
    m["phys_sequence_only"] = tm["rhpy"]
    m["phys_neighbours_only"] = (tm["bf"] * hp + (1 - tm["bf"]) * hs) / hs
    m["phys_burial_only"] = (bf * tm["hpya"] + (1 - bf) * hs) / hs
    # ---- learned ablation (same grouped folds as Experiment 1) ------------------------------------------------
    from rhpy_seq import kaggle_stages as KS
    rsa, _ = KS.load_rsa(c.K, c.cfg.get("RSA_JSON"))
    F = C.sequence_features(m, c.K.seqs, rsa)
    seq_cols, nbr_cols, bf_cols = C.feature_sets(F, m)
    for col in nbr_cols:
        F[col] = m[col].to_numpy(np.float32)
        F[col] = F[col].fillna(0.0)
    F["phys_rhpy"] = m.rhpy.to_numpy(np.float32)
    sets = {"lrn_seq": seq_cols, "lrn_seq_nbr": seq_cols + nbr_cols, "lrn_seq_bf": seq_cols + bf_cols,
            "lrn_full": seq_cols + nbr_cols + bf_cols, "lrn_full_stacked": seq_cols + nbr_cols + bf_cols + ["phys_rhpy"]}
    y = m.rhpy_actual.to_numpy(np.float64)
    cap = int(E.get("max_train_rows") or 0)
    for name, cols in sets.items():
        p = np.full(len(m), np.nan, np.float32)
        Xa = F[cols].to_numpy(np.float32)
        for f in np.unique(fold):
            te = np.flatnonzero(fold == f)
            tr = C.sample_rows(fold != f, cap, seed + int(f))
            if len(tr) < 50:
                continue
            p[te] = C.predict_chunked(_lgbm(seed).fit(Xa[tr], y[tr]), Xa[te])
        m[name] = p
        del Xa
        c.log(f"Experiment 3: learned configuration {name} done")
    del F
    C.add_methods(c, m, list(PHYS)[:3] + list(LEARNED), {**{k: v for k, v in PHYS.items() if k != "rhpy"}, **LEARNED})
    # ---- metrics -------------------------------------------------------------------------------------------
    rows = []
    for fam, dct in (("physics (label-free)", PHYS), ("learned (grouped CV)", LEARNED),
                     ("ORACLE diagnostic (not deployable)", ORACLE)):
        meth = {v: k for k, v in dct.items() if k in m and np.isfinite(m[k].astype(float)).any()}
        if meth:
            tb = MX.table(m, meth, n_boot=nb, n_boot_spearman=nbs, seed=seed)
            tb.insert(0, "family", fam)
            rows.append(tb)
    tab = pd.concat(rows, ignore_index=True)
    tab.to_csv(d / "ablation_metrics.csv", index=False)
    deltas = []
    for col, lab in list(PHYS.items())[:3] + list(LEARNED.items()) + list(ORACLE.items()):
        if col in m and np.isfinite(m[col].astype(float)).any():
            deltas.append(dict(configuration=lab, column=col,
                               **MX.paired_delta(m[col], m.rhpy, m.rhpy_actual, m.pdb_id, nb, seed)))
    pd.DataFrame(deltas).to_csv(d / "ablation_minus_full_pipeline_paired.csv", index=False)
    # contribution of each ingredient (physics): full - (other ingredient only)
    _figure(tab, d / "ablation.png")
    (d / "ablation_info.json").write_text(json.dumps(dict(type_means=tinfo, folds="same as Experiment 1"), indent=1))
    C.write_readme(d, "Experiment 3 - ablation", [
        "* `ablation_metrics.csv` -- every configuration with PDB-bootstrap 95 % CIs, in three families:",
        "  * **physics (label-free)** -- the deployable pipeline with one ingredient replaced by its type mean "
        "(type means of the PREDICTED values, cross-fitted: computed from the chains of the other CV folds, see "
        "`type_means_cross_fitted.csv`);",
        "  * **learned (grouped CV)** -- LightGBM on growing feature sets (sequence; + neighbours; + burial; full; "
        "+ physics rHpy);",
        "  * **ORACLE diagnostic** -- uses the S4 structure or the actual BF.  These are upper bounds / an error "
        "decomposition and must NOT be presented as the performance of the sequence-only model.",
        "* `ablation_minus_full_pipeline_paired.csv` -- configuration minus the full pipeline, paired bootstrap.",
        f"* type means: {tinfo}",
    ])
    full = tab[tab.column == "rhpy"].iloc[0]
    c.log(f"Experiment 3: full pipeline r = {full.pearson_r:.3f}; "
          + "; ".join(f"{r.column} r = {r.pearson_r:.3f}" for r in tab.itertuples() if r.column != "rhpy"))
    return dict(configurations=len(tab), type_means=tinfo)


def _figure(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = tab.dropna(subset=["pearson_r"]).iloc[::-1]
    colors = {"physics (label-free)": "#4C72B0", "learned (grouped CV)": "#55A868",
              "ORACLE diagnostic (not deployable)": "#BBBBBB"}
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.5))
    v = t.pearson_r.to_numpy()
    lo = (v - t.pearson_r_lo.to_numpy()).clip(0) if "pearson_r_lo" in t else None
    hi = (t.pearson_r_hi.to_numpy() - v).clip(0) if "pearson_r_hi" in t else None
    ax.barh(t.method, v, xerr=None if lo is None else [lo, hi], color=[colors[f] for f in t.family], capsize=3,
            hatch=None)
    for i, col in enumerate(t.column):
        if col == "rhpy":
            ax.barh(i, v[i], color="#C44E52")
    ax.set_xlabel("Pearson r, predicted vs actual rHpy (PDB-bootstrap 95 % CI)")
    ax.set_title("Ablation (grey = ORACLE diagnostics, not deployable)")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(str(path).replace(".png", ".pdf"))
    plt.close(fig)
