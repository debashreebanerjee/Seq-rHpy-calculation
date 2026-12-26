"""Experiment 1 -- proper baselines for predicted rHpy.

Every baseline that learns from data is trained and evaluated by K-fold cross-validation over the evaluation
groups, with folds GROUPED by PDB entry AND by 30 %-identity sequence cluster (a protein and its homologues are
never split between training and test folds).  These baselines therefore see actual rHpy values of other
proteins -- an advantage the sequence-only pipeline (which uses no rHpy labels at all) does not have.

  null_rhpy_1            rHpy = 1 (every group like solvent; the previous comparison)
  global_mean            training-fold mean rHpy
  aa_mean                mean rHpy of the residue type (amino acid)
  group_mean             mean rHpy of the functional-group type (AM, HP, RS, PH, CM, ...)
  aa_group_mean          mean rHpy of (amino acid, group index) -- the full 'group identity'
  random_forest_seq      RandomForest on hand-crafted sequence features (no RSA, no contacts)
  xgboost_seq            XGBoost on the same features (LightGBM if xgboost is not installed)
  random_forest_seq_rsa  RandomForest on sequence features + the SAME predicted RSA the pipeline uses
  nn_onehot_window       MLP on a one-hot sequence window (+/- 7 residues) + group type
  nn_esm2_embedding      MLP on ESM-2 650M residue embeddings (PCA 64, fitted inside each fold) + group type
  pipeline               the sequence-only pipeline (predicted contacts -> neighbour lists -> Hpy_A; predicted BF)

Metrics: Pearson, Spearman, R^2, MAE, RMSE, bias with PDB-bootstrap 95 % CIs, and the paired difference
pipeline - baseline (same bootstrap draws) with a bootstrap p-value.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import common as C
from . import metrics as MX

DESCR = {
    "bl_null_1": "rHpy = 1 (solvent-like)", "bl_global_mean": "training-fold global mean",
    "bl_aa_mean": "amino-acid-specific mean", "bl_group_mean": "functional-group-type mean",
    "bl_aa_group_mean": "(amino acid, group) mean", "bl_rf_seq": "Random forest, sequence features",
    "bl_xgb_seq": "XGBoost, sequence features", "bl_rf_seq_rsa": "Random forest, sequence + predicted RSA",
    "bl_nn_onehot": "MLP, one-hot sequence window", "bl_nn_esm": "MLP, ESM-2 embeddings",
    "rhpy": "PIPELINE: sequence-only predicted contacts + predicted burial (no rHpy labels)",
}


def _mean_by(tr, te, key, y="rhpy_actual"):
    keys = key if isinstance(key, list) else [key]
    g = tr.groupby(keys, observed=True)[y].mean().rename("_mu").reset_index()
    for k_ in keys:
        g[k_] = g[k_].astype(str)
    t = pd.DataFrame({k_: te[k_].astype(str).to_numpy() for k_ in keys})
    v = t.merge(g, on=keys, how="left")["_mu"].to_numpy()
    return np.where(np.isfinite(v), v, tr[y].mean())


def _rf(seed, trees):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=trees, min_samples_leaf=5, max_features=0.33, n_jobs=C.n_workers(),
                                 random_state=seed)


def _gbm(seed):
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            min_child_weight=5, reg_lambda=1.0, n_jobs=C.n_workers(), random_state=seed,
                            tree_method="hist"), "xgboost"
    except Exception:                                    # noqa: BLE001
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=600, num_leaves=63, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, min_child_samples=20, n_jobs=C.n_workers(), random_state=seed,
                             verbosity=-1), "lightgbm (xgboost not installed)"


def _mlp(seed):
    """MLP with standardised inputs AND target, L2 1e-2, early stopping on a 10 % validation split."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    net = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 64), alpha=1e-2, batch_size=256,
                                                       learning_rate_init=1e-3, max_iter=300, early_stopping=True,
                                                       n_iter_no_change=15, random_state=seed))
    return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())


def run(c):
    E = c.S["experiments"]
    seed, k, trees = int(E["seed"]), int(E["cv_folds"]), int(E["rf_trees"])
    cap = int(E.get("max_train_rows") or 0)
    d = C.out_dir(c, "exp1_baselines")
    log = c.log
    m = C.eval_table(c)
    seqs = c.K.seqs
    from rhpy_seq import kaggle_stages as KS
    rsa, _ = KS.load_rsa(c.K, c.cfg.get("RSA_JSON"))
    ident = c.root / "derived" / "eval_chain_identity.csv"
    clu = pd.read_csv(ident).set_index("chain_uid").eval_cluster_30.to_dict() if ident.exists() else {}
    fold, comp, k = C.cv_folds(m, clu, k, seed)
    m["cv_fold"] = fold.astype(np.int8)
    fa = m.drop_duplicates("chain_uid")[["chain_uid", "pdb_id", "cv_fold"]].copy()
    fa["cv_group"] = fa.chain_uid.astype(str).map(comp)
    fa["cluster_30"] = fa.chain_uid.astype(str).map(clu)
    fa.to_csv(d / "cv_fold_assignment.csv", index=False)
    log(f"Experiment 1: {len(m):,} groups, {m.chain_uid.nunique()} chains, {k} grouped folds; "
        f"rows per fold {np.bincount(fold).tolist()}; learned models train on <= {cap or 'all'} rows per fold")
    F = C.sequence_features(m, seqs, rsa)
    seq_cols, _, bf_cols = C.feature_sets(F, m)
    Xs = F[seq_cols].to_numpy(np.float32)
    Xsr = F[seq_cols + bf_cols].to_numpy(np.float32) if bf_cols else None
    G1 = F[[x for x in F.columns if x.startswith("grp_")] + ["group_index"]].to_numpy(np.float32)
    del F
    from . import esm_embed
    emb = esm_embed.load(c)
    have_esm = emb is not None and all(str(u) in emb for u in m.chain_uid.cat.categories)
    y = m.rhpy_actual.to_numpy(np.float64)
    P = {col: np.full(len(m), np.nan, np.float32) for col in DESCR if col != "rhpy"}
    P["bl_null_1"][:] = 1.0
    gbm_name = None
    t0 = time.time()

    def esm_rows(idx):
        sub = m.iloc[idx]
        Z = np.zeros((len(idx), next(iter(emb.values())).shape[1]), np.float32)
        pos = sub.res_idx0.to_numpy()
        for u, r in sub.groupby("chain_uid", observed=True, sort=False).indices.items():
            Z[r] = emb[str(u)][pos[r]]
        return np.hstack([Z, G1[idx]])

    def chunks(idx, size=500_000):
        return [idx[s: s + size] for s in range(0, len(idx), size)]

    for f in range(k):
        te = np.flatnonzero(fold == f)
        trm = fold != f
        if len(te) == 0 or trm.sum() < 50:
            continue
        cols = ["res_aa", "group_code", "group_index", "rhpy_actual"]
        mtr, mte = m.loc[trm, cols], m.iloc[te][cols]
        P["bl_global_mean"][te] = mtr.rhpy_actual.mean()
        P["bl_aa_mean"][te] = _mean_by(mtr, mte, "res_aa")
        P["bl_group_mean"][te] = _mean_by(mtr, mte, "group_code")
        P["bl_aa_group_mean"][te] = _mean_by(mtr, mte, ["res_aa", "group_index"])
        del mtr, mte
        tr = C.sample_rows(trm, cap, seed + f)
        P["bl_rf_seq"][te] = C.predict_chunked(_rf(seed, trees).fit(Xs[tr], y[tr]), Xs[te])
        gbm, gbm_name = _gbm(seed)
        P["bl_xgb_seq"][te] = C.predict_chunked(gbm.fit(Xs[tr], y[tr]), Xs[te])
        if Xsr is not None:
            P["bl_rf_seq_rsa"][te] = C.predict_chunked(_rf(seed, trees).fit(Xsr[tr], y[tr]), Xsr[te])
        lo, hi = y[tr].min(), y[tr].max()
        OHtr = np.hstack([C.onehot_window(m.iloc[tr], seqs, 7), G1[tr]])
        net = _mlp(seed).fit(OHtr, y[tr])
        del OHtr
        for ch in chunks(te):
            P["bl_nn_onehot"][ch] = np.clip(net.predict(np.hstack([C.onehot_window(m.iloc[ch], seqs, 7), G1[ch]])),
                                            lo, hi)
        if have_esm:
            net = _mlp(seed).fit(esm_rows(tr), y[tr])
            for ch in chunks(te):
                P["bl_nn_esm"][ch] = np.clip(net.predict(esm_rows(ch)), lo, hi)
        log(f"Experiment 1: fold {f + 1}/{k} done ({len(te):,} test groups, trained on {len(tr):,}, "
            f"{time.time() - t0:.0f}s)")
    for col, v in P.items():
        m[col] = v
    used = [col for col in P if np.isfinite(m[col]).any()]
    descr = dict(DESCR)
    descr["bl_xgb_seq"] = f"gradient boosting ({gbm_name}), sequence features" if gbm_name else descr["bl_xgb_seq"]
    C.add_methods(c, m, used + ["cv_fold"], {col: descr[col] for col in used})
    # ---- metrics -------------------------------------------------------------------------------------------
    methods = {descr[col]: col for col in ["rhpy"] + used}
    nb = int(E["n_boot"])
    tab = MX.table(m, methods, n_boot=nb, seed=seed)
    tab = tab.sort_values("pearson_r", ascending=False)
    tab.to_csv(d / "baseline_metrics.csv", index=False)
    pd_rows = []
    for col in used:
        r = MX.paired_delta(m.rhpy, m[col], m.rhpy_actual, m.pdb_id, nb, seed)
        pd_rows.append(dict(baseline=descr[col], column=col, **r))
    paired = pd.DataFrame(pd_rows)
    paired.to_csv(d / "pipeline_minus_baseline_paired.csv", index=False)
    m[C.KEY + ["pdb_id", "group_code", "res_aa", "rhpy_actual", "rhpy", "cv_fold"] + used].to_parquet(
        d / "out_of_fold_predictions.parquet", index=False)
    _figure(tab, d / "baseline_comparison.png")
    best = tab[tab.column != "rhpy"].iloc[0] if (tab.column != "rhpy").any() else None
    pipe = tab[tab.column == "rhpy"].iloc[0]
    beats = paired[(paired.delta_pearson_r_lo > 0)].baseline.tolist() if "delta_pearson_r_lo" in paired else []
    summary = dict(n_groups=int(len(m)), n_chains=int(m.chain_uid.nunique()), n_pdb=int(m.pdb_id.nunique()),
                   cv_folds=k, cv_grouping="PDB entry + 30 % identity cluster (union)",
                   max_train_rows_per_fold=cap or None,
                   pipeline=dict(pearson_r=pipe.pearson_r, MAE=pipe.MAE, ci=[pipe.get("pearson_r_lo"),
                                                                           pipe.get("pearson_r_hi")]),
                   best_baseline=None if best is None else dict(name=best.method, pearson_r=best.pearson_r,
                                                                MAE=best.MAE),
                   pipeline_significantly_better_pearson_than=beats,
                   esm_embedding_baseline="included" if have_esm else "not available (no embeddings)")
    (d / "baseline_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    C.write_readme(d, "Experiment 1 - baselines", [
        "* `baseline_metrics.csv` -- every method on the same functional groups: Pearson, Spearman, R2, MAE, RMSE, "
        "bias with PDB-bootstrap 95 % CIs (`*_lo`, `*_hi`).",
        "* `pipeline_minus_baseline_paired.csv` -- paired bootstrap of pipeline minus baseline (delta_pearson_r > 0 "
        "and delta_MAE < 0 favour the pipeline; `p_*` two-sided bootstrap p-values).",
        "* `out_of_fold_predictions.parquet` -- every prediction; `cv_fold_assignment.csv` -- folds (grouped by "
        "PDB entry and 30 % identity cluster).",
        "* Learned baselines see actual rHpy of OTHER proteins through CV; the pipeline uses no rHpy labels.",
        f"* Learned models are fitted on at most {cap or 'all'} randomly sampled training-fold rows per fold "
        "(means use all rows); predictions cover every test row.",
        "* Fixed hyper-parameters (no tuning on the test folds): RF 300 trees / min leaf 5 / max_features 0.33; "
        "XGBoost 600 trees / depth 6 / lr 0.05; MLP 256-64 (standardised inputs and target, L2 1e-2, early "
        "stopping, predictions clipped to the training-target range).",
        "* ESM-2 baseline: last-layer residue embeddings reduced to 64 dimensions by a PCA fitted (without labels) "
        "on a sample of evaluation chains, + group type.",
    ])
    if c.S["cleanup"]["delete_esm_embeddings_after_use"] and esm_embed.path(c).exists():
        from ..cleanup import delete_files
        delete_files(sorted(esm_embed.path(c).glob("*")), "esm_embeddings_after_experiment_1", c.root, log)
    log(f"Experiment 1: pipeline r = {pipe.pearson_r:.3f}; best baseline "
        f"{'-' if best is None else f'{best.method} r = {best.pearson_r:.3f}'}")
    return summary


def _figure(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = tab.dropna(subset=["pearson_r"]).iloc[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(12, 0.45 * len(t) + 1.5), sharey=True)
    col = ["#C44E52" if c_ == "rhpy" else "#4C72B0" for c_ in t.column]
    for ax, k_, lab in ((axs[0], "pearson_r", "Pearson r"), (axs[1], "MAE", "MAE")):
        v = t[k_].to_numpy()
        lo = (v - t.get(f"{k_}_lo", pd.Series(v)).to_numpy()).clip(0)
        hi = (t.get(f"{k_}_hi", pd.Series(v)).to_numpy() - v).clip(0)
        ax.barh(t.method, v, xerr=[lo, hi], color=col, capsize=3)
        ax.set_xlabel(f"{lab} (PDB-bootstrap 95 % CI)")
        ax.grid(axis="x", alpha=.3)
    axs[0].set_title("rHpy: pipeline (red) vs baselines")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(str(path).replace(".png", ".pdf"))
    plt.close(fig)
